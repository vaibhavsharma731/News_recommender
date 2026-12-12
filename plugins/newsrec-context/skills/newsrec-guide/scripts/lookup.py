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
SKIP_PATHS = {"scratch/entity_env", "scratch/entity_cache", "scratch/entity_hf", "data/cache"}
TEXT_SUFFIXES = {".py", ".js", ".css", ".html", ".sql", ".md", ".txt", ".sh", ".yaml",
                 ".yml", ".ps1", ".toml", ".svg", ".json", ".ipynb"}
SPECIAL = {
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
    "render.yaml": "Render deployment blueprint, build, entry point and environment defaults.",
    "requirements.txt": "Laptop development and ML dependencies.",
    "requirements-entities.txt": "Optional entity extraction dependencies.",
    "requirements-serving.txt": "Lean cloud serving dependencies.",
    "frontend/index.html": "Application shell, controls, panel IDs, styles and script order.",
    "docs/operator-ui-audit.md": "Visual inventory of operator controls, request and job states, and desktop and mobile captures.",
    "docs/operator-ui-captures.pdf": "Bookmarked desktop and mobile screenshots before and after the operator UI changes.",
    "frontend/css/operations.css": "Operator Data workspace, request traffic, job stages, stale readings and reduced-motion styles.",
    "frontend/js/request_activity.js": "Count overlapping browser API calls and display in-flight, settled and failed transfers in the operator masthead.",
    "frontend/css/workspace.css": "Responsive Overview, Monitoring, Settings and operator masthead styles, animations and reduced motion.",
    "frontend/css/media/printing-press.webp": "Newspaper printing press photograph used on the Overview cover.",
    "frontend/favicon.svg": "Application favicon.",
    "frontend/js/api.js": "ConnectionManager, selected API origin, admin session and request helpers.",
    "frontend/js/app.js": "Role routing, operator masthead, connection mode labels and dataset selection.",
    "frontend/js/overview.js": "Overview registry counts, recent articles, processing history and navigation shortcuts.",
    "frontend/js/state.js": "Shared browser session state and defaults.",
    "frontend/js/ui.js": "Shared rendering and article evidence drawer.",
    "frontend/js/evaluator.js": "Recommendation evaluation cards and comparison interactions.",
    "frontend/js/hero.js": "Hero panel and its data rendering.",
    "frontend/js/tabs.js": "Discovery tabs, article lists, news and search.",
    "frontend/js/hybrid_lab.js": "Live Hybrid Lab controls, request payload, timings and explanations.",
    "frontend/js/editor.js": "Editor Studio upload, manual entry, preprocessing and job polling.",
    "frontend/js/admin.js": "Administration UI for connections, storage, workers and AWS actions.",
    "frontend/js/monitoring.js": "Process sampling, stale readings, execution history and individual run details, latency and storage.",
    "frontend/js/archive_navigator.js": "Date, filter and pagination state within a dataset archive.",
    "deploy/kaggle_live_worker.ipynb": "Runnable Live Kaggle worker and tunnel.",
    "deploy/kaggle_v2_worker.ipynb": "Runnable Precompute Kaggle embedder, cross-encoder and tunnel.",
    "deploy/install-render.sh": "Serving dependencies and optional CPU model installation.",
    "deploy/rds/create_reader.sql": "Reader-role privileges for an RDS deployment.",
    "deploy/rds/preflight.sql": "RDS extension, permissions and database preflight checks.",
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
    if name.startswith("data/uploads/") or name.startswith(".pytest_tmp"):
        return "Job input or temporary CSV fixture."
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
