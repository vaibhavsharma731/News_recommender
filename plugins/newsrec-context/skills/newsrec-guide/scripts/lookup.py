"""Locate project evidence without importing NewsRec or contacting its services."""

import argparse
import ast
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


SKILL = Path(__file__).resolve().parent.parent
LAPTOP = Path(r"D:\indian express\Recommendation system\news recommender base")
SOURCE_SKILL = Path("plugins/newsrec-context/skills/newsrec-guide")
SKIP_DIRS = {".git", "venv", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
SKIP_PATHS = {"scratch/entity_env", "scratch/entity_cache", "scratch/entity_hf", "scratch/v2lab", "data/cache"}
TEXT_SUFFIXES = {".py", ".js", ".css", ".html", ".sql", ".md", ".txt", ".sh", ".yaml",
                 ".yml", ".ps1", ".toml", ".svg", ".json", ".ipynb"}
SPECIAL = {
    "tests/test_two_pipeline_separation.py": "Test table isolation, manual Live ingestion and full and lightweight registry filtering.",
    "db/dataset_repository.py": "Dataset CRUD, schema isolation, optional per-schema metrics and lightweight registry lists.",
    "api/dataset_routes.py": "Registry management API and optional lightweight listings for Search and V2-C comparison.",
    ".env": "Laptop runtime settings. Inspect key presence without exposing values.",
    ".env.example": "Documented configuration keys and example defaults.",
    ".env.worker.live": "Laptop persistence for the Live worker endpoint.",
    ".env.worker.precompute": "Laptop persistence for the Precompute worker endpoint.",
    ".gitignore": "Source distribution boundaries and exclusions.",
    ".python-version": "Python runtime requested by this checkout.",
    ".vscode/settings.json": "Local editor preferences.",
    "aaa.txt": "Earlier audit notes. Check each claim against source.",
    "aaaa.txt": "Later fixes and benchmark notes. Historical measurements.",
    "NewsRecs_doc.docx": "November design and performance report. Earlier architecture.",
    "newsrec_live_codex_research_bundle (1).zip": "Nested preparation, active learning and model selection archives with notebooks and draft labels.",
    "config.py": "Model revisions, token and candidate budgets, scoring controls, switches and pipeline version.",
    "docs/LIVE_V2C.md": "Live V2-C setup, archive preparation and fresh HNSW comparisons, early results, signal counts, event evidence, sampling, evaluation, export, controls and performance.",
    "api/gpu_routes.py": "Provider-bound local Kaggle and Colab URL pairing, notebook controls, explicit Start power opt-in, A/B transport selection, release checks and model-worker exclusion, verified pairing and header states.",
    "api/kaggle_jobs.py": "Colab CSV admission and expiry, Kaggle A/B CSV and CPU check admission, article ID checks, managed direct and HTTPS routing, monitoring and cleanup.",
    "deploy/rds/worker_b.py": "Owner-only migration generator for the separate worker B login and rotate_writer_b function.",
    "deploy/rds/setup_v2c_writer.sql": "One-time V2-C writer provisioning and bounded password rotation for the queue owner.",
    "api/v2c_direct.py": "NEWSREC_KAGGLE_V2C_DIRECT single-use job access, pre-install checks, independent PostgreSQL writers, checkpoint grants and shared IP cleanup.",
    "api/v2c_relay.py": "A/B job-scoped V2-C HTTPS access, staged row ownership checks and serialized publication.",
    "deploy/kaggle_relay.py": "Kaggle V2-C HTTPS client, digest checks, CSV inference and result uploads.",
    "api/kaggle_bundle.py": "Interactive Colab V2-C import and private Kaggle notebook, reviewed sources, pre-install stop check, direct database secrets or one-job HTTPS access.",
    "db/kaggle_queue.py": "A/B power, runs, claims, article ID reservations, temporary CSV and relay payloads and shutdown.",
    "deploy/kaggle_job.py": "Kaggle CPU database checks, V2-C checkpoint handoff and single-run GPU executor for direct and relayed jobs.",
    "tests/test_kaggle_jobs.py": "Colab job lifecycle, manual Kaggle and Colab proof and disconnect validation, A/B power, CSV reservations, direct writer isolation, concurrent publication, CPU checks, stop races, packaging and release tests.",
    "api/kaggle_provider.py": "Kaggle SDK adapter for separate private A/B notebooks, GPU and CPU runs, quota, downloads and fixed log diagnostics.",
    "src/compute_control.py": "Cooperative batch pause and stop, stage, job counters, update times and idle notification.",
    "src/inference_cache.py": "Bounded local SQLite checkpoints for matching remote inference batches.",
    "frontend/js/gpu.js": "Laptop model URLs, local V2-C article and batch progress across URL and backend panels, interactive Colab imports, single Kaggle dashboard, pickup limits and alerts, phase timers, GPU samples, staging, saved and reused rows, controls, quota, header and cached notebook status for Monitoring.",
    "frontend/css/gpu.css": "Responsive Kaggle A/B controls, master power, CSV job fields, timings and GPU quota.",
    "tests/test_gpu_control.py": "Notebook pairing, Kaggle adapter contract, controls and checkpoint tests.",
    "tests/gpu_dashboard.test.js": "Node checks for scrolling, filter restoration, V2-C anchor selection, saved and forced HNSW repeats, provisional and final results, cancellation, local article and batch counters, unavailable status, pipeline and provider selection, job controls, secondary status in the header and connectivity.",
    "tests/pipeline_guide.test.js": "Node tests for the three Overview maps, nested groups, walkthrough controls, component coverage and boost arithmetic.",
    "tests/test_frontend_layout_structure.py": "DOM checks for independent Precompute, Live, Live V2-C and Search workspaces, editor and admin panels and Overview maps.",
    "tests/monitoring_dashboard.test.js": "Node checks for the active V2-C dataset, running and paused jobs, request samples, missing values, stale resources and conditional history columns.",
    "deploy/build_kaggle_v2c.py": "Generate the authenticated Live V2-C notebook from the Live worker.",
    "deploy/README.md": "Backend processing, full Kaggle jobs, Kaggle worker Start, pairing, V2-C relay, database grants, recovery and manual URLs.",
    "deploy/build_colab.py": "Generate three standalone Colab notebooks with optional dashboard workers.",
    "deploy/live_v2c/kaggle_live_v2c.ipynb": "Kaggle GPU worker for V2-C builds with ordered article IDs.",
    "deploy/live_v2c/colab_live_v2c.ipynb": "Colab V2-C embedding and extraction with ordered IDs and optional worker.",
    "tests/test_deploy_notebooks.py": "Check notebook pairs, generated Colab code, routes and opt-in authentication.",
    "frontend/css/archive.css": "Article picker, Live filters, selected story, independent match count, ranking options, timing and results.",
    "frontend/css/tabs.css": "Precompute and Search controls and discovery styling.",
    "frontend/css/v2c.css": "Shared Live and V2-C cover and panels, V2-C three-column dashboard, pool and filtering panels, early matches, signal details, sticky review bar, inline history, mobile layout and Computation form.",
    "frontend/js/v2c.js": "V2-C databases, scrolling pool, filters, paired Live anchors, saved similarities switch and actual retrieval method, early matches, publication order, freshness, signal counts, GLiNER matches, group evidence, ratings, timing, export and Computation-only builds.",
    "live_pipline_v2/build.py": "Validate CSV, stage model outputs locally or in RDS and acquire the V2-C publication lock.",
    "live_pipline_v2/checkpoints.py": "Managed direct V2-C 10,000-row RDS checkpoints, retry validation, publication and cleanup.",
    "live_pipline_v2/controls.py": "Request-scoped retrieval and scoring switches for Live V2-C.",
    "live_pipline_v2/jobs.py": "Local CSV upload, V2-C build or event refresh, stage counters and progress timestamps.",
    "live_pipline_v2/archive_neighbors.py": "Build exhaustive cosine shortlists offline and verify the snapshot and vectors before installing IDs for V2-C archive reads.",
    "live_pipline_v2/datasets.py": "V2-C database registry, validated schema names, scoped SQL, neighbor table access and saved article counts with a fallback for missing snapshots.",
    "live_pipline_v2/studio.py": "V2-C databases, hosted reads with inline registration and HNSW depth, status, protected setup, cached filters for fully visible publications, IST years, event key filter, paging, preview, deadlines, event membership checks and local compute.",
    "live_pipline_v2/ingestion.py": "Shared Kaggle and exclusive CLI writer locks, publication_lock, worker contract, inference and legacy import.",
    "tests/test_v2c_studio.py": "Test V2-C setup, forced HNSW, archive reuse and invalidation, hosted reads, published filter counts, relay, restricted publication, recovery, rollback, sampling, all eight signals, preview, editorial links, GLiNER matches, group evidence, deadlines and worker contract.",
    "tests/test_v2c_scale.py": "Opt-in 100,000-row V2-C synthetic HTTP and nearest-neighbor checks.",
    "docs/LIVE_PIPLINE_V2.md": "Independent Live V2 research, runbook, scale tests and rollout gates.",
    "docs/LIVE_V2_CLUSTERING.md": "V2-A through D research, quality and latency comparison, refresh and rollback.",
    "docs/LIVE_V2_TRIALS.md": "V2 quality, model trials, 500 ms HTTP measurements and limitations.",
    "research/event_entity/evaluate_v2_archive.py": "Read archived lists, corpus features and V2 ranking diagnostics.",
    "research/event_entity/v2_cluster_trials.py": "Compare V2 cluster rankings and replay retrieval on an isolated local probe.",
    "research/event_entity/v2_models.py": "Run offline entity and embedding candidates on local news samples.",
    "research/event_entity/v2_trials.py": "Score entity spans, thresholds and direct story recovery.",
    "research/event_entity/v2_rank_trials.py": "Compare BM25, LambdaMART, embedding and diversity rankings.",
    "live_pipline_v2/clustering.py": "Build or remove chronological event and narrative postings and explain affinity to the first report.",
    "live_pipline_v2/storage.py": "Publish V2 articles, check writer privileges and HNSW availability, index groups and invalidate C snapshots.",
    "tests/test_live_pipline_v2.py": "Test V2 serving, clustering, conflict checks, refresh and rollback.",
    "live_pipline_v2/events.py": "Check event conflicts and recurring news bulletins in V2.",
    "live_pipline_v2/ranking.py": "Check V2 evidence, report shared typed names and score contributions, rank matches and apply optional cluster diversity.",
    "live_pipline_v2/benchmark.py": "Measure database or loopback HTTP lookup times, successes and errors.",
    "live_pipline_v2/__main__.py": "Live V2 corpus, clustering, recommendation, evaluation and benchmark commands.",
    "live_pipline_v2/routes.py": "Generic Live V2 read API and shared time and concurrency limits.",
    "live_pipline_v2/retrieval.py": "V2 vector, lexical, cluster and link retrieval with fresh HNSW or generation-checked archive and process neighbor reuse, signal_report, retrieval paths, event keys and archive search breadth.",
    "render.yaml": "Render deployment blueprint, build, entry point and environment defaults.",
    "requirements.txt": "Laptop development and ML dependencies.",
    "requirements-entities.txt": "Optional entity extraction dependencies.",
    "requirements-serving.txt": "Lean cloud serving dependencies.",
    "frontend/index.html": "Design tab, pool and filtering controls, Overview pipeline architecture controls and detail dialog, separate Precompute, Live, Live V2-C and Search views, backend, Kaggle and Colab tabs, named V2-C forms and event key filter, Kaggle power and expandable Monitoring sections, IDs, styles and scripts.",
    "docs/operator-ui-audit.md": "Visual inventory of operator controls, request and job states, and desktop and mobile captures.",
    "docs/operator-ui-captures.pdf": "Bookmarked desktop and mobile screenshots before and after the operator UI changes.",
    "frontend/css/operations.css": "Computation tabs, matching backend and Kaggle job panels, datasets, request traffic, stages, stale server readings and reduced motion.",
    "frontend/js/request_activity.js": "Show overlapping browser API calls in the shared masthead and exclude intentional cancellations from failures.",
    "frontend/css/layout.css": "Workbench layout, Overview activity and shortcuts, and responsive workspace grids.",
    "frontend/css/pipeline_guide.css": "Animated Design steps and responsive grouped Overview diagrams, sticky walkthrough controls, step reveals, compact layout and detail dialog.",
    "frontend/css/workspace.css": "Shared palette and navigation across nine views, Overview cover and activity panels, Monitoring badge and header, Settings and reduced motion.",
    "frontend/css/monitoring.css": "Responsive pipeline progress, measured values, server resources, storage, reader requests and expandable run history.",
    "frontend/css/media/printing-press.webp": "Newspaper printing press photograph used on the Overview cover.",
    "frontend/favicon.svg": "Application favicon.",
    "frontend/js/api.js": "ConnectionManager, selected API origin, admin session, header and activity polling, lightweight dataset lists, V2-C setup and request helpers.",
    "frontend/js/app.js": "Workspace navigation and Design activation, V2-C direct startup, deferred loading of other desks, laptop compute and Overview diagram links, masthead, article shortcuts, connection labels and dataset selection.",
    "frontend/js/overview.js": "Overview registry counts, recent articles routed to Precompute or Live, processing history, navigation, architecture map startup and initial fragment alignment.",
    "frontend/js/pipeline_guide.js": "Interactive Design tab and Overview maps for Precompute, Live and Live V2-C with grouped steps, boost examples, detail dialogs and a narrated walkthrough.",
    "frontend/js/state.js": "Shared browser session state and defaults.",
    "frontend/js/ui.js": "Shared rendering and article evidence drawer.",
    "frontend/js/evaluator.js": "Recommendation evaluation cards and comparison interactions.",
    "frontend/js/hero.js": "Hero panel and its data rendering.",
    "frontend/js/tabs.js": "Saved article feed, pinned stories from Overview and Search, archive queries and Search dataset selection without storage scans.",
    "api/editor_routes.py": "Editor endpoints, Live CSV ingestion, manual publication, embedding preprocessing and historical entity status.",
    "frontend/js/hybrid_lab.js": "Standalone Live article selection, result count, retrieval controls, coverage, timings and ranking evidence.",
    "frontend/js/editor.js": "Live dataset availability, three Computation routes, backend pipeline and dataset selection, CSV upload, Live publication, preprocessing and job polling.",
    "frontend/js/admin.js": "Operator settings for connections, storage, named datasets, V2-C article counts, setup and build routing, workers and AWS actions.",
    "frontend/js/monitoring.js": "Visible-page polling, measured server resources, stale samples, storage tables, reader response times, run filters, trends and recorded stage details.",
    "api/server.py": "API assembly, database and V2-C availability, Reader recommendations and per-pipeline serving instrumentation.",
    "api/monitoring_routes.py": "Recent recommendation outcomes, managed activity, resources, execution summaries, latency and storage.",
    "db/repository.py": "Article and signal persistence with committed compute progress for monitoring.",
    "monitoring/activity.py": "Process-local recommendation timing, inflight counts, empty results and errors for three pipelines.",
    "frontend/js/activity.js": "Active jobs, dataset-matched V2-C article counts, average rate, heartbeat age, worker status, index publication, idle summary, traffic and navigation badge.",
    "tests/test_monitoring_activity.py": "Check job progress, API traffic counters, header status and protected activity fields.",
    "frontend/js/archive_navigator.js": "Shared article filters and paging with optional Live search scopes and inclusive date controls.",
    "deploy/live_pipeline/kaggle_live_worker.ipynb": "Runnable BGE-only Live Kaggle worker and tunnel.",
    "deploy/live_pipeline/colab_live_worker.ipynb": "Colab Live BGE embeddings with optional worker.",
    "deploy/precomputation/kaggle_precomputation.ipynb": "Runnable Precompute Kaggle embedder, cross-encoder and tunnel.",
    "deploy/precomputation/colab_precomputation.ipynb": "Colab Precompute embeddings and cross-encoder with optional worker.",
    "deploy/install-render.sh": "Serving dependencies and optional CPU model installation.",
    "deploy/rds/create_reader.sql": "Reader-role privileges for an RDS deployment.",
    "deploy/rds/preflight.sql": "Check export readiness, including Live search rows and optional entity consistency.",
    "api/recommendations/live_story.py": "Rank Live articles with PostgreSQL retrieval, story rules, editorial boosts, MMR and separate section suggestions.",
    "src/scoring.py": "Shared domain multipliers, retrieval score normalization, signal agreement for other ranking paths and MMR.",
    "src/experimental_ranker.py": "Offline five-class research model and 47-feature schema. Live requests and worker bundles exclude it.",
    "research/event_entity/evaluate_live.py": "Historical replay of judged Live pairs. Current Live ignores the entity overrides used by this experiment.",
    "start_local_backend.ps1": "Start the laptop API with its virtual environment and allow the configured frontend origin.",
    "scratch/_inspect_large.py": "Inspect Hive dump column, post-type and domain distributions.",
    "scratch/_inspect_large2.py": "Check Hive dump line widths, column counts and record types.",
    "models/experimental_ranker/manifest.json": "Expected artifact digest, inputs, classes and research metadata.",
    "models/experimental_ranker/experimental_ranker.joblib": "Serialized Level 2 research model. See adjacent manifest and provenance.",
}


def repo_root(explicit):
    def is_repo(path):
        return all((path / name).is_file() for name in
                   ("api/server.py", "db/pipeline.py", "deploy/kaggle_live_worker.py"))

    if explicit:
        path = Path(explicit).resolve()
        if is_repo(path):
            return path
        raise ValueError(f"No NewsRec checkout at {path}")
    starts = [Path.cwd()]
    if os.getenv("NEWSREC_ROOT"):
        starts.append(Path(os.environ["NEWSREC_ROOT"]))
    starts.extend([SKILL, LAPTOP])
    for start in starts:
        path = start.resolve()
        for candidate in (path, *path.parents):
            if is_repo(candidate):
                return candidate
    raise ValueError("Supply --root with the path to a NewsRec checkout.")


def project_files(root, include_generated=False):
    def raise_error(exc):
        raise exc

    for directory, dirs, names in os.walk(root, onerror=raise_error):
        parent = Path(directory)
        if not include_generated:
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS
                       and (parent / d).relative_to(root).as_posix() not in SKIP_PATHS]
        dirs.sort(key=str.casefold)
        for name in sorted(names, key=str.casefold):
            yield (parent / name).relative_to(root).as_posix()


def searchable(name):
    path = Path(name)
    if path.name.startswith(".env"):
        return path.name == ".env.example"
    if name.startswith(("data/", ".pytest_tmp", "scratch/entity_run/", "plugins/newsrec-context/")):
        return False
    return path.suffix.lower() in TEXT_SUFFIXES or path.name in {".gitignore", ".python-version"}


def source_lines(path):
    if path.suffix == ".ipynb":
        with path.open(encoding="utf-8-sig") as f:
            cells = json.load(f)["cells"]
        for i, cell in enumerate(cells, 1):
            for n, line in enumerate("".join(cell.get("source", [])).splitlines(), 1):
                yield f"cell {i}, line {n}", line
        return
    with path.open(encoding="utf-8-sig", errors="replace") as f:
        for n, line in enumerate(f, 1):
            if path.name == ".env.example":
                line = line.split("=", 1)[0] if "=" in line and not line.lstrip().startswith("#") else ""
            yield str(n), line


def purpose(root, name):
    if name in SPECIAL:
        return SPECIAL[name]
    path = root / name
    if path.name.startswith(".env"):
        return "Private configuration. Path only."
    if name.startswith(".pytest_tmp"):
        return "Temporary test fixture."
    if name.startswith("data/uploads/"):
        return "Job input."
    if name.startswith("data/articles_batches/"):
        return "Local article corpus batch or selection."
    if name.startswith("data/"):
        return "Local data and taxonomy audit output."
    if name.startswith("scratch/entity_run/"):
        return "Entity research input, intermediate result or measurement."
    if path.name == "__init__.py":
        return "Python package initializer."
    if path.stat().st_size == 0:
        return "Empty file in this checkout."
    if path.suffix == ".py":
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        if name.startswith("tests/test_"):
            tests = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and n.name.startswith("test_")]
            if tests:
                return "Regression coverage includes " + ", ".join(tests[:2]) + "."
        doc = ast.get_docstring(tree)
        if doc:
            return doc.splitlines()[0].strip()[:180]
        symbols = [n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
        if symbols:
            return "Entry points include " + ", ".join(symbols[:3]) + "."
    if path.suffix == ".md":
        for _, line in source_lines(path):
            if line.startswith("# "):
                return line[2:].strip()
    if path.suffix == ".css":
        return "Styles for " + path.stem + "."
    if name.startswith("research/"):
        return "Event and entity evaluation reference data."
    return path.stem.replace("_", " ").replace("-", " ") + "."


def catalog_contents(root):
    groups = defaultdict(list)
    for name in sorted(project_files(root), key=str.casefold):
        if name.startswith(("plugins/newsrec-context/", ".agents/plugins/")) or name == "AGENTS.md":
            continue
        parts = name.split("/")
        group = "/".join(parts[:-1]) or "Repository root"
        groups[group].append((name, " ".join(purpose(root, name).split()).replace("|", " / ")))
    count = sum(len(items) for items in groups.values())
    lines = ["# Project file catalog", "", f"{count} application, operations, research, configuration and local artifact paths.",
             "Paths are relative to the project root. The catalog omits the navigator itself. The lookup can enumerate installed dependencies, model caches, bytecode and Git internals by filename with --files and --all-files.", ""]
    for group, entries in groups.items():
        lines.extend([f"## {group}", "", "| Path | Contents |", "| --- | --- |"])
        lines.extend(f"| {name} | {detail} |" for name, detail in entries)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n", count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="Explicit NewsRec repository root")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--find", metavar="LITERAL", help="Locate a literal in project source and notebook cells")
    modes.add_argument("--files", metavar="SUBSTRING", help="List matching paths, case-insensitively")
    modes.add_argument("--write-catalog", action="store_true", help="Refresh the catalog in the selected checkout")
    modes.add_argument("--check-catalog", action="store_true", help="Check that the saved catalog matches this checkout")
    parser.add_argument("--all-files", action="store_true", help="Include generated and installed paths in filename searches")
    args = parser.parse_args()
    if args.all_files and args.files is None:
        parser.error("--all-files requires --files")
    if args.find == "":
        parser.error("--find requires a nonempty literal")
    try:
        root = repo_root(args.root)
        if args.write_catalog or args.check_catalog:
            contents, count = catalog_contents(root)
            target = root / SOURCE_SKILL / "references/files.md"
            if args.check_catalog:
                if not target.is_file() or target.read_text(encoding="utf-8") != contents:
                    print("The file catalog differs from this checkout. Review the changes before refreshing it.", file=sys.stderr)
                    return 1
                print(f"File catalog matches all {count} paths.")
                return 0
            target.write_text(contents, encoding="utf-8", newline="\n")
            print(f"Cataloged {count} paths in {target}")
            return 0
        needle = (args.files if args.files is not None else args.find).casefold()
        hits = 0
        for name in project_files(root, args.all_files):
            if args.files is not None:
                if needle in name.casefold():
                    print(name)
                    hits += 1
            elif searchable(name):
                for location, line in source_lines(root / name):
                    if needle in line.casefold():
                        print(f"{name}:{location}")
                        hits += 1
        if not hits:
            print("No matches.", file=sys.stderr)
        return 0 if hits else 1
    except (OSError, ValueError, SyntaxError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
