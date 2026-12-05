"""
Lightweight, shared stage-timing and pipeline tracing primitives for Newsroom Recommender.

Design invariants:
  - Uses time.perf_counter() strictly for elapsed durations (never wall-clock subtraction
    or frontend animation timers).
  - Uses timezone-aware UTC timestamps for started_at / end_at / events.
  - Zero fabricated timings: skipped or interrupted stages never pretend to have inferred durations.
  - Sanitizes event/error strings so credentials, tokens, or URLs with secrets are never persisted.
"""
from __future__ import annotations

import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple


_SECRET_PATTERNS = (
    re.compile(r"(postgresql(?:\+\w+)?://[^:\s]+:)([^@\s]+)(@)", re.I),
    re.compile(r"(token|password|secret|authorization|x-admin-token|x-worker-token)\s*[:=]\s*\S+", re.I),
    re.compile(r"(https?://[^\s?]+)\?[^\s]+", re.I),
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def sanitize_log_message(message: Optional[str], max_len: int = 500) -> str:
    """Strip credentials, tokens, and URL query strings before saving telemetry."""
    raw = str(message or "").strip()
    if not raw:
        return ""
    cleaned = _SECRET_PATTERNS[0].sub(r"\1***\3", raw)
    cleaned = _SECRET_PATTERNS[1].sub(r"\1=[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[2].sub(r"\1", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def detect_environment_name() -> str:
    """Return canonical deployment environment identity for execution history snapshots."""
    url = os.getenv("DATABASE_URL", "")
    if "rds.amazonaws.com" in url.lower() or os.getenv("RENDER"):
        return "aws_rds"
    return "local"


@dataclass
class StageResult:
    name: str
    start_ms: float          # UTC epoch ms at stage start
    end_ms: float            # UTC epoch ms at stage end
    elapsed_ms: float        # Monotonic perf_counter duration
    articles_processed: int = 0
    status: str = "completed"
    stage_order: int = 0
    batch_count: Optional[int] = None
    throughput_rps: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class StageTimer:
    """Context manager measuring one pipeline stage via time.perf_counter()."""

    def __init__(
        self,
        name: str,
        ctx: Optional["ExecutionContext"] = None,
        *,
        stage_order: int = 0,
    ):
        self.name = name
        self.ctx = ctx
        self.stage_order = stage_order
        self.elapsed_ms: float = 0.0
        self._t0: float = 0.0
        self.start_ms: float = 0.0
        self.end_ms: float = 0.0
        self.status: str = "completed"

    def __enter__(self) -> "StageTimer":
        self._t0 = time.perf_counter()
        self.start_ms = time.time() * 1000
        return self

    def __exit__(self, exc_type, *_):
        self.end_ms = time.time() * 1000
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000
        if exc_type is InterruptedError:
            self.status = "cancelled"
        elif exc_type is not None:
            self.status = "failed"
        if self.ctx is not None:
            self.ctx.record_stage(self)
        return False

    def to_stage_result(
        self,
        articles_processed: int = 0,
        batch_count: Optional[int] = None,
        status: Optional[str] = None,
        **extra,
    ) -> StageResult:
        rps = None
        if articles_processed > 0 and self.elapsed_ms > 0:
            rps = round(articles_processed / (self.elapsed_ms / 1000.0), 3)
        return StageResult(
            name=self.name,
            start_ms=self.start_ms,
            end_ms=self.end_ms,
            elapsed_ms=round(self.elapsed_ms, 2),
            articles_processed=articles_processed,
            status=status or self.status,
            stage_order=self.stage_order,
            batch_count=batch_count,
            throughput_rps=rps,
            extra=extra,
        )


@contextmanager
def timed_stage(ctx: "ExecutionContext", name: str, articles_processed: int = 0, **extra):
    t = StageTimer(name)
    try:
        yield t
    finally:
        t.__exit__(None, None, None)
        result = t.to_stage_result(articles_processed=articles_processed, **extra)
        ctx._stages.append(result)


class ExecutionContext:
    """Accumulates monotonic StageResult records for one pipeline execution."""

    def __init__(self, operation: str, job_id: Optional[str] = None):
        self.operation = operation
        self.job_id = job_id
        self._stages: List[StageResult] = []
        self._start_perf = time.perf_counter()
        self._start_utc = utc_now()

    def record_stage(
        self,
        timer: StageTimer,
        articles_processed: int = 0,
        batch_count: Optional[int] = None,
        status: Optional[str] = None,
        **extra,
    ):
        self._stages.append(
            timer.to_stage_result(
                articles_processed=articles_processed,
                batch_count=batch_count,
                status=status,
                **extra,
            )
        )

    def stage(self, name: str, stage_order: int = 0) -> StageTimer:
        return StageTimer(name, ctx=self, stage_order=stage_order)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start_perf) * 1000.0

    def to_dict(self) -> dict:
        stages_list = [s.to_dict() for s in self._stages]
        flat = {
            s.name: round(s.elapsed_ms, 1)
            for s in self._stages
            if s.status not in ("skipped", "waiting", "not_applicable")
        }
        return {
            "operation": self.operation,
            "job_id": self.job_id,
            "total_elapsed_ms": round(self.elapsed_ms(), 1),
            "stages": stages_list,
            "stage_timings_flat": flat,
        }

    def flat_timings(self) -> Dict[str, float]:
        return {
            s.name: round(s.elapsed_ms, 1)
            for s in self._stages
            if s.status not in ("skipped", "waiting", "not_applicable")
        }

    def get_stage(self, name: str) -> Optional[StageResult]:
        for s in self._stages:
            if s.name == name:
                return s
        return None


class PipelineTracer:
    """
    Shared DB-backed stage & event instrumentation helper used by cached CSV,
    live CSV, live embedding backfill, and single-article publishing workflows.
    Never lets monitoring errors abort the primary pipeline transaction.
    """

    def __init__(
        self,
        db,
        record_id: Optional[str],
        *,
        planned_stages: Optional[Iterable[Tuple[str, int]]] = None,
    ):
        self.db = db
        self.record_id = record_id
        self._active_perf: Dict[str, Tuple[float, datetime, int]] = {}
        self._stage_ms: Dict[str, float] = {}
        self._orders: Dict[str, int] = {}
        self._last_sample_perf = 0.0
        self._sample_count = 0

        if planned_stages and record_id:
            try:
                from db.monitoring_repository import MonitoringRepository
                ordered = list(planned_stages)
                for name, order in ordered:
                    self._orders[name] = order
                MonitoringRepository.init_planned_stages(db, record_id, ordered)
            except Exception:
                pass

    def start_stage(self, stage_name: str, *, stage_order: Optional[int] = None, message: Optional[str] = None) -> None:
        order = stage_order if stage_order is not None else self._orders.get(stage_name, len(self._orders) + 1)
        self._orders[stage_name] = order
        now = utc_now()
        self._active_perf[stage_name] = (time.perf_counter(), now, order)
        if not self.record_id or self.db is None:
            return
        try:
            from db.monitoring_repository import MonitoringRepository
            MonitoringRepository.upsert_stage(
                self.db,
                self.record_id,
                stage_name=stage_name,
                stage_order=order,
                status="running",
                started_at=now,
            )
            if message:
                MonitoringRepository.add_event(
                    self.db,
                    self.record_id,
                    event_type="stage_started",
                    stage_name=stage_name,
                    message=sanitize_log_message(message),
                )
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                pass

    def finish_stage(
        self,
        stage_name: str,
        *,
        status: str = "completed",
        articles_processed: int = 0,
        batch_count: Optional[int] = None,
        extra: Optional[dict] = None,
        message: Optional[str] = None,
    ) -> float:
        entry = self._active_perf.pop(stage_name, None)
        end_at = utc_now()
        if entry is not None:
            t0, started_at, order = entry
            elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        else:
            started_at = end_at
            order = self._orders.get(stage_name, len(self._orders) + 1)
            elapsed_ms = 0.0

        self._stage_ms[f"{stage_name}_ms"] = round(elapsed_ms, 2)
        throughput = None
        if articles_processed > 0 and elapsed_ms > 0:
            throughput = round(articles_processed / (elapsed_ms / 1000.0), 3)

        if not self.record_id or self.db is None:
            return elapsed_ms
        try:
            from db.monitoring_repository import MonitoringRepository
            MonitoringRepository.upsert_stage(
                self.db,
                self.record_id,
                stage_name=stage_name,
                stage_order=order,
                status=status,
                started_at=started_at,
                end_at=end_at,
                duration_ms=elapsed_ms,
                articles_processed=articles_processed,
                batch_count=batch_count,
                throughput_rps=throughput,
                extra=extra,
            )
            evt_msg = message or f"{stage_name} {status} in {round(elapsed_ms, 1)} ms"
            MonitoringRepository.add_event(
                self.db,
                self.record_id,
                event_type="stage_completed" if status == "completed" else status,
                stage_name=stage_name,
                message=sanitize_log_message(evt_msg),
            )
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                pass
        return elapsed_ms

    def skip_stage(self, stage_name: str, *, reason: str = "Skipped") -> None:
        order = self._orders.get(stage_name, len(self._orders) + 1)
        now = utc_now()
        if not self.record_id or self.db is None:
            return
        try:
            from db.monitoring_repository import MonitoringRepository
            MonitoringRepository.upsert_stage(
                self.db,
                self.record_id,
                stage_name=stage_name,
                stage_order=order,
                status="skipped",
                started_at=now,
                end_at=now,
                duration_ms=0.0,
                extra={"reason": sanitize_log_message(reason)},
            )
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                pass

    def abort_running_stages(self, status: str = "cancelled") -> None:
        for name in list(self._active_perf.keys()):
            self.finish_stage(name, status=status, message=f"{name} {status}")

    def log_event(self, event_type: str, message: str, *, stage_name: Optional[str] = None) -> None:
        if not self.record_id or self.db is None:
            return
        try:
            from db.monitoring_repository import MonitoringRepository
            MonitoringRepository.add_event(
                self.db,
                self.record_id,
                event_type=event_type,
                stage_name=stage_name,
                message=sanitize_log_message(message),
            )
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                pass

    def maybe_record_resource_sample(self, snap_dict: dict, *, source: str = "backend") -> None:
        if not self.record_id or self.db is None or self._sample_count >= 120:
            return
        now_perf = time.perf_counter()
        if self._last_sample_perf and (now_perf - self._last_sample_perf) < 4.0:
            return
        self._last_sample_perf = now_perf
        self._sample_count += 1
        try:
            from db.monitoring_repository import MonitoringRepository
            MonitoringRepository.add_resource_sample(
                self.db,
                self.record_id,
                source=source,
                cpu_pct=snap_dict.get("cpu_percent"),
                ram_mb=snap_dict.get("ram_mb"),
                gpu_util_pct=snap_dict.get("gpu_util_pct"),
                gpu_mem_mb=snap_dict.get("gpu_mem_used_mb"),
            )
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                pass

    def stage_timings(self) -> Dict[str, float]:
        return dict(self._stage_ms)
