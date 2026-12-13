"""Operator commands for a single V2 database."""
import argparse
import json
from contextlib import nullcontext

from db.connection import engine
from .ingestion import cursor, import_live, ingest_csv, recipe, writer
from .retrieval import recommend
from .storage import activate, init, status, withdraw


def main():
    parser = argparse.ArgumentParser(prog="python -m live_pipline_v2")
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("init", "activate", "status"):
        subs.add_parser(name)
    build = subs.add_parser("build-c", help="Stage a CSV and atomically publish Live V2-C")
    build.add_argument("path")
    build.add_argument("--batch-size", default=128, type=int)
    csv = subs.add_parser("ingest")
    csv.add_argument("path")
    csv.add_argument("--batch-size", default=128, type=int)
    live = subs.add_parser("import-live")
    live.add_argument("dataset_id")
    live.add_argument("--source-revision", required=True)
    live.add_argument("--batch-size", default=250, type=int)
    cluster = subs.add_parser("cluster", help="Refresh optional offline story groups")
    cluster.add_argument("--mode", required=True, choices=("off", "b", "c", "d"))
    request = subs.add_parser("recommend")
    request.add_argument("article_id")
    request.add_argument("--top-k", type=int, default=5)
    subs.add_parser("withdraw").add_argument("ids", nargs="+")
    subs.add_parser("evaluate").add_argument("pairs")
    bench = subs.add_parser("benchmark")
    bench.add_argument("--requests", type=int, default=500)
    bench.add_argument("--clients", type=int, default=1)
    bench.add_argument("--exact-checks", type=int, default=10)
    bench.add_argument("--studio", action="store_true", help="Benchmark the V2-C dashboard path")
    bench.add_argument("--loopback-port", type=int, help="Measure an enabled local V2 HTTP server")
    args = parser.parse_args()
    if engine is None or engine.dialect.name != "postgresql":
        parser.error("Configure the primary PostgreSQL database")
    if not 1 <= getattr(args, "batch_size", 1) <= 1000:
        parser.error("Batch size must be between 1 and 1000")
    writes = args.action in {"init", "activate", "ingest", "import-live", "withdraw", "cluster"}
    with writer(engine) if writes else nullcontext():
        result = run(args)
    print(json.dumps(result, default=str, ensure_ascii=False, indent=2))


def run(args):
    if args.action == "build-c":
        from .build import build_c
        return build_c(engine, args.path, args.batch_size)
    if args.action == "ingest":
        result = ingest_csv(engine, args.path, args.batch_size)
    elif args.action == "import-live":
        result = import_live(engine, args.dataset_id, args.source_revision, args.batch_size)
    elif args.action == "evaluate":
        from .evaluation import evaluate
        result = evaluate(engine, args.pairs)
    elif args.action == "benchmark":
        from .benchmark import measure
        result = measure(engine, args.requests, args.clients, args.exact_checks, args.loopback_port, studio=args.studio)
    else:
        with cursor(engine) as cur:
            if args.action == "init":
                init(cur, recipe())
                result = {"initialized": True, "recipe": recipe()}
            elif args.action == "cluster":
                from .clustering import rebuild
                result = rebuild(cur, args.mode)
            elif args.action == "recommend":
                result = recommend(cur, args.article_id, args.top_k)
            elif args.action == "withdraw":
                result = {"withdrawn": withdraw(cur, args.ids)}
            else:
                if args.action == "activate":
                    activate(cur)
                result = status(cur)
    return result


if __name__ == "__main__":
    main()
