"""GLiNER entity extraction for the Live pipeline.

Only one new neural model is introduced (:data:`config.GLINER_MODEL`).  It is
pinned to a verified revision, runs on the Live worker (GPU 1 on a T4x2), and is
invoked **at ingestion time** - never on an indexed live request.  Live requests
only read the persisted ``article_entities`` rows.

Extraction and ranking are deliberately separate features:

* ``config.LIVE_ENTITY_EXTRACTION_ENABLED`` controls whether new ingestion jobs
  populate entity rows and whether the resumable backfill is allowed to run.
* ``config.LIVE_ENTITY_RANKING_ENABLED`` (plus a per-request flag) controls
  whether the ranking path reads those rows.

Disabling ranking therefore never deletes data.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
import urllib.request
from dataclasses import dataclass
from typing import Iterable, Sequence

import config

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ALIAS_STOP = {"of", "the", "and", "for", "in", "on", "at", "to", "a", "an"}
ENTITY_LABELS: tuple[str, ...] = tuple(config.GLINER_LABELS)


def normalize_entity_name(value: str) -> str:
    """NFKC, lowercase, punctuation-free surface form used as the storage key."""
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    words = _WORD_RE.findall(text)
    return " ".join(words).strip()


def entity_key(surface: str) -> str:
    return normalize_entity_name(surface)


def entity_aliases(surface: str) -> set[str]:
    """Deterministic aliases: the full name plus a conservative acronym.

    This mirrors the research preparation notebook (``norm_entity``/``aliases``)
    so an article saying ``Supreme Court`` can share an entity with one saying
    ``SC`` without fuzzy matching or a corpus-wide scan.
    """
    name = normalize_entity_name(surface)
    if not name:
        return set()
    out = {name}
    words = name.split()
    if 2 <= len(words) <= 6:
        acronym = "".join(w[0] for w in words if w not in _ALIAS_STOP)
        if len(acronym) >= 3:
            out.add(acronym)
    # A leading article is common in editorial copy ("the RBI").
    if words and words[0] in {"the", "a", "an"} and len(words) > 1:
        out.add(" ".join(words[1:]))
    return out


def extraction_text(title: str, description: str = "", body: str = "") -> str:
    """Bounded lead text.  Body is capped so extraction cost cannot grow without limit."""
    lead = f"{str(title or '').strip()}. {str(description or '').strip()}".strip(". ")
    body_part = str(body or "").strip()
    combined = f"{lead}. {body_part}" if body_part else lead
    return combined[: int(config.ENTITY_TEXT_MAX_CHARS)]


def sanitize_predictions(raw: Iterable[dict], *, extraction_version: str | None = None) -> list[dict]:
    """Normalise a worker payload into stable, de-duplicated entity rows."""
    version = extraction_version or config.ENTITY_EXTRACTION_VERSION
    best: dict[tuple[str, str], dict] = {}
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip().lower()
        surface = str(item.get("text") or "").strip()
        key = entity_key(surface)
        if not key or label not in ENTITY_LABELS:
            continue
        try:
            score = float(item.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        row = {
            "entity_key": key,
            "surface": surface[:200],
            "label": label,
            "score": round(max(0.0, min(1.0, score)), 4),
            "extraction_version": version,
        }
        slot = (label, key)
        if slot not in best or row["score"] > best[slot]["score"]:
            best[slot] = row
    ordered = sorted(best.values(), key=lambda r: (-r["score"], r["label"], r["entity_key"]))
    return ordered[: int(config.ENTITY_MAX_PER_ARTICLE)]


# ─── Remote worker client ────────────────────────────────────────────────────

def _remote_headers() -> dict:
    headers = {"User-Agent": "NewsRec-Entity-Client", "Content-Type": "application/json"}
    token = getattr(config, "REMOTE_MODEL_TOKEN", "").strip()
    if token:
        headers["X-Worker-Token"] = token
    return headers


class EntityExtractionCancelled(InterruptedError):
    """Raised immediately when an entity extraction or /process job is cancelled."""


class RemoteEntityWorkerError(RuntimeError):
    """Raised when the remote Live worker fails and CPU fallback is disabled."""


class GLiNERClient:
    """Extract entities locally or through the Live worker's ``/extract_entities`` / ``/process``.

    The remote path is preferred whenever a Live worker URL is configured.
    When ``cpu_fallback`` is ``False`` (the default when ``LIVE_MODEL_URL`` is
    set), worker downtime raises ``RemoteEntityWorkerError`` so large ingestion or
    backfill jobs pause/fail cleanly for resumption instead of silently moving
    thousands of articles onto Render CPU.  Credentials and full request bodies
    are never logged.
    """

    def __init__(self, base_url: str = "", *, model_name: str | None = None,
                 revision: str | None = None, threshold: float | None = None,
                 cpu_fallback: bool | None = None):
        self.base_url = (base_url or "").rstrip("/")
        self.model_name = model_name or config.GLINER_MODEL
        self.revision = revision or config.GLINER_REVISION
        self.threshold = float(config.GLINER_THRESHOLD if threshold is None else threshold)
        if cpu_fallback is None:
            self.cpu_fallback = bool(getattr(config, "LIVE_ENTITY_CPU_FALLBACK", False)) if self.base_url else True
        else:
            self.cpu_fallback = bool(cpu_fallback)
        self.last_used_remote = bool(self.base_url)
        self.remote_device = None
        self._local = None
        self._remote_broken = False
        self._cancelled = False
        self._session = None
        self.stats = {"calls": 0, "process_calls": 0, "texts": 0, "roundtrip_ms": 0.0,
                      "worker_ms": 0.0, "retries": 0, "fallbacks": 0, "last_batch": 0,
                      "cancelled": 0, "failed_batches": 0}

    # -- cancellation --------------------------------------------------------
    def cancel(self) -> None:
        """Request cooperative cancellation of the current batch loop."""
        self._cancelled = True

    def reset_cancel(self) -> None:
        self._cancelled = False

    def _check_cancel(self, cancel_check=None) -> None:
        if self._cancelled:
            self.stats["cancelled"] = self.stats.get("cancelled", 0) + 1
            raise EntityExtractionCancelled("Entity extraction cancelled")
        if callable(cancel_check):
            cancel_check()

    def _http(self):
        """Persistent session (one TCP/TLS handshake per worker, not per batch)."""
        if self._session is None:
            import requests
            from requests.adapters import HTTPAdapter
            session = requests.Session()
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=0)
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            self._session = session
        return self._session

    def close(self) -> None:
        if self._session is not None:
            try:
                self._session.close()
            except Exception:  # noqa: BLE001
                pass
            self._session = None

    # -- local model ---------------------------------------------------------
    def _local_model(self):
        if self._local is None:
            from gliner import GLiNER  # imported lazily so the main API stays light
            self._local = GLiNER.from_pretrained(self.model_name, revision=self.revision)
        return self._local

    def _local_extract(self, texts: Sequence[str]) -> list[list[dict]]:
        model = self._local_model()
        out: list[list[dict]] = []
        # gliner 0.2.x exposes batch_predict_entities; older builds only predict.
        batch = getattr(model, "batch_predict_entities", None)
        if callable(batch):
            results = batch(list(texts), ENTITY_LABELS, threshold=self.threshold,
                            flat_ner=False, multi_label=False)
            for result in results:
                out.append([dict(x) for x in (result or [])])
        else:
            for text in texts:
                out.append([dict(x) for x in (model.predict_entities(
                    text, ENTITY_LABELS, threshold=self.threshold, flat_ner=False) or [])])
        return out

    # -- remote --------------------------------------------------------------
    @staticmethod
    def _validate_entities_payload(data: object, expected_len: int,
                                   expected_ids: Sequence[str] | None = None) -> list[list[dict]]:
        if not isinstance(data, dict):
            raise ValueError("Remote entity worker returned non-dict JSON")
        if expected_ids is not None and data.get("ids") is not None:
            if list(data["ids"]) != list(expected_ids):
                raise ValueError("Remote entity worker returned mismatched article IDs or order")
        entities = data.get("entities")
        if not isinstance(entities, list) or len(entities) != expected_len:
            raise ValueError(
                f"Remote entity worker returned {len(entities) if isinstance(entities, list) else 'invalid'} "
                f"items, expected {expected_len}"
            )
        out: list[list[dict]] = []
        for batch in entities:
            if batch is None:
                out.append([])
                continue
            if not isinstance(batch, list) or any(not isinstance(item, dict) for item in batch):
                raise ValueError("Remote entity worker returned invalid entity item schema")
            out.append(list(batch))
        return out

    def _post_with_retry(self, endpoint: str, payload: bytes, *, timeout: int = 120,
                         cancel_check=None) -> tuple[dict, float]:
        import requests
        last_exc: Exception | None = None
        for attempt in range(6):
            self._check_cancel(cancel_check)
            try:
                started = time.perf_counter()
                resp = self._http().post(f"{self.base_url}{endpoint}", data=payload,
                                         headers=_remote_headers(), timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                return data, (time.perf_counter() - started) * 1000
            except (EntityExtractionCancelled, InterruptedError):
                raise
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else 0
                last_exc = exc
                if 400 <= status < 500 and status != 429:
                    break
            except requests.ReadTimeout as exc:
                # The worker may still be computing; resubmission occupies another slot.
                last_exc = exc
                break
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
            busy = getattr(getattr(last_exc, "response", None), "status_code", None) == 429
            if attempt >= (5 if busy else 2):
                break
            self.stats["retries"] += 1
            time.sleep(min(2 ** attempt, 8))
        response = getattr(last_exc, "response", None)
        reason = f"HTTP {response.status_code}" if response is not None else type(last_exc).__name__
        if response is not None and response.status_code == 429:
            reason += " (Kaggle worker busy)"
        raise RemoteEntityWorkerError(f"Live worker {endpoint} failed: {reason}. Check the live notebook and retry.") from last_exc

    def _post(self, texts: Sequence[str], batch_size: int, *,
              ids: Sequence[str] | None = None, cancel_check=None) -> list[list[dict]]:
        body: dict = {
            "texts": list(texts),
            "labels": list(ENTITY_LABELS),
            "threshold": self.threshold,
            "batch_size": max(1, int(batch_size)),
        }
        if ids is not None:
            body["ids"] = [str(x) for x in ids]
        payload = json.dumps(body).encode("utf-8")
        data, elapsed_ms = self._post_with_retry("/extract_entities", payload, cancel_check=cancel_check)
        validated = self._validate_entities_payload(data, len(texts), expected_ids=ids)
        self.last_used_remote = True
        self.remote_device = data.get("device") or self.remote_device
        self.stats["calls"] += 1
        self.stats["texts"] += len(texts)
        self.stats["roundtrip_ms"] += elapsed_ms
        self.stats["worker_ms"] += float(data.get("server_ms") or 0.0)
        self.stats["last_batch"] = len(texts)
        return validated

    def process_batch(
        self,
        texts: Sequence[str] | None = None,
        *,
        embedding_texts: Sequence[str] | None = None,
        entity_texts: Sequence[str] | None = None,
        embed: bool = True,
        entities: bool = True,
        embed_batch_size: int = 128,
        entity_batch_size: int | None = None,
        ids: Sequence[str] | None = None,
        cancel_check=None,
    ) -> dict:
        """Call ``/process`` on the Live worker so GPU 0 (BGE) and GPU 1 (GLiNER) overlap.

        ``embedding_texts`` must be the exact token-budgeted ``text_embed`` and
        ``entity_texts`` the separately prepared extraction text.  ``texts`` is
        the legacy single list, used only when a stage-specific list is absent.
        Both lists describe the same articles in the same order as ``ids``.
        """
        import numpy as np
        embed_items = [str(t or "") for t in (embedding_texts if embedding_texts is not None else texts or [])]
        entity_items = [str(t or "") for t in (entity_texts if entity_texts is not None else texts or [])]
        if embed and not embed_items:
            raise ValueError("embedding_texts must not be empty when embed=True")
        if entities and not entity_items:
            raise ValueError("entity_texts must not be empty when entities=True")
        if embed and entities and len(embed_items) != len(entity_items):
            raise ValueError("embedding_texts and entity_texts must describe the same articles")
        expected = len(embed_items) if embed else len(entity_items)
        if not expected:
            return {
                "vectors": np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32) if embed else None,
                "entities": [] if entities else None,
                "concurrent": False,
                "server_ms": 0.0,
            }
        if not self.base_url or self._remote_broken:
            raise RemoteEntityWorkerError("Remote Live worker URL is not configured or unavailable.")
        if ids is not None and len(ids) != expected:
            raise ValueError("ids length must match texts length")
        self._check_cancel(cancel_check)
        micro = int(entity_batch_size or config.ENTITY_MICROBATCH_SIZE)
        body: dict = {
            "embed": bool(embed),
            "entities": bool(entities),
            "labels": list(ENTITY_LABELS),
            "threshold": self.threshold,
            "embed_batch_size": max(1, int(embed_batch_size)),
            "entity_batch_size": max(1, micro),
        }
        if embed:
            body["embedding_texts"] = embed_items
        if entities:
            body["entity_texts"] = entity_items
        if ids is not None:
            body["ids"] = [str(x) for x in ids]
        payload = json.dumps(body).encode("utf-8")
        data, elapsed_ms = self._post_with_retry("/process", payload, timeout=180, cancel_check=cancel_check)
        if not isinstance(data, dict):
            raise RemoteEntityWorkerError("Remote /process returned non-dict JSON")
        if ids is not None and data.get("ids") is not None and list(data["ids"]) != [str(x) for x in ids]:
            raise RemoteEntityWorkerError("Remote /process returned mismatched article IDs or order")
        vectors_out = None
        if embed:
            vecs = np.asarray(data.get("vectors", []), dtype=np.float32)
            if vecs.shape != (len(embed_items), config.EMBEDDING_DIM) or not np.isfinite(vecs).all():
                raise RemoteEntityWorkerError(
                    f"Remote /process returned invalid vectors shape {vecs.shape}, expected {(len(embed_items), config.EMBEDDING_DIM)}"
                )
            vectors_out = vecs
        entities_out = None
        if entities:
            raw_ents = self._validate_entities_payload(data, len(entity_items), expected_ids=ids)
            entities_out = [sanitize_predictions(batch) for batch in raw_ents]
        self.last_used_remote = True
        self.remote_device = data.get("device") or self.remote_device
        self.stats["calls"] += 1
        self.stats["process_calls"] = self.stats.get("process_calls", 0) + 1
        self.stats["texts"] += expected
        self.stats["roundtrip_ms"] += elapsed_ms
        self.stats["worker_ms"] += float(data.get("server_ms") or 0.0)
        self.stats["last_batch"] = expected
        return {
            "ids": data.get("ids"),
            "vectors": vectors_out,
            "entities": entities_out,
            "concurrent": bool(data.get("concurrent")),
            "server_ms": float(data.get("server_ms") or 0.0),
        }

    # -- public --------------------------------------------------------------
    def extract(self, texts: Sequence[str], *, batch_size: int | None = None,
                microbatch_size: int | None = None, ids: Sequence[str] | None = None,
                cpu_fallback: bool | None = None, cancel_check=None) -> list[list[dict]]:
        """Return one sanitised entity list per input text.

        Never silently returns fewer results than ``texts``.  Successful batches
        are preserved; if a batch fails, either CPU fallback processes only the
        remaining tail (when ``cpu_fallback=True``) or ``RemoteEntityWorkerError``
        is raised so large ingestion/backfill jobs can pause and resume.
        """
        items = [str(t or "") for t in texts]
        if not items:
            return []
        if ids is not None and len(ids) != len(items):
            raise ValueError("ids length must match texts length")
        http_size = max(1, int(batch_size or config.ENTITY_BATCH_SIZE))
        micro_size = max(1, int(microbatch_size or config.ENTITY_MICROBATCH_SIZE))
        allow_fallback = self.cpu_fallback if cpu_fallback is None else bool(cpu_fallback)

        raw: list[list[dict]] = []
        if self.base_url and not self._remote_broken:
            try:
                for start in range(0, len(items), http_size):
                    self._check_cancel(cancel_check)
                    sub_ids = ids[start:start + http_size] if ids is not None else None
                    raw.extend(self._post(
                        items[start:start + http_size],
                        micro_size,
                        ids=sub_ids,
                        cancel_check=cancel_check,
                    ))
            except (EntityExtractionCancelled, InterruptedError):
                raise
            except Exception as exc:  # noqa: BLE001
                self.stats["failed_batches"] = self.stats.get("failed_batches", 0) + 1
                if not allow_fallback:
                    self.last_used_remote = False
                    raise RemoteEntityWorkerError(
                        f"Remote entity extraction failed after {len(raw)}/{len(items)} items "
                        f"({exc}); CPU fallback is disabled."
                    ) from exc
                print(
                    f"[Entity] Remote extraction unavailable ({type(exc).__name__}); "
                    f"preserving {len(raw)} remote results and using local model for remaining {len(items) - len(raw)}."
                )
                self._remote_broken = True
                self.last_used_remote = False
                self.stats["fallbacks"] += 1

        if len(raw) < len(items):
            if self.base_url and not allow_fallback:
                raise RemoteEntityWorkerError(
                    "Remote entity worker is unavailable and CPU fallback is disabled."
                )
            self.last_used_remote = False
            for start in range(len(raw), len(items), http_size):
                self._check_cancel(cancel_check)
                raw.extend(self._local_extract(items[start:start + http_size]))
                self.stats["texts"] += min(http_size, len(items) - start)

        if len(raw) != len(items):
            raise RuntimeError(f"Entity extraction length mismatch: got {len(raw)} for {len(items)} inputs")
        return [sanitize_predictions(batch) for batch in raw]

    def status(self) -> dict:
        return {
            "model": self.model_name,
            "revision": self.revision,
            "threshold": self.threshold,
            "labels": list(ENTITY_LABELS),
            "extraction_version": config.ENTITY_EXTRACTION_VERSION,
            "mode": "remote" if (self.base_url and not self._remote_broken) else "local",
            "last_used_remote": self.last_used_remote,
            "stats": dict(self.stats),
        }


_client: GLiNERClient | None = None


def get_entity_extractor(*, role: str = "live", fresh: bool = False) -> GLiNERClient:
    """Process-wide client, matching the existing shared-model convention."""
    global _client
    url = config.LIVE_MODEL_URL if role == "live" else config.PRECOMPUTE_MODEL_URL
    if fresh or _client is None or (_client.base_url or "") != (url or ""):
        _client = GLiNERClient(url)
    return _client


def reset_entity_extractor() -> None:
    global _client
    if _client is not None:
        _client.close()
    _client = None
