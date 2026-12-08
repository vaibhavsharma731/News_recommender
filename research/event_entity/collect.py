"""Run from the repository root with the project interpreter."""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from db.connection import engine, SessionLocal
from db.models import Article
from src.story_signals import extract_story_signals

WORK = ROOT / "scratch/entity_run"
WORK.mkdir(parents=True, exist_ok=True)
SEED = "97135"


def save(name, data):
    (WORK / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf8")


def main():
    if engine.url.host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("A loopback live database is required")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from api.server import RecommendRequest, _compute_live_article_recommendations
    with SessionLocal() as db:
        db.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
        db.execute(text("SET LOCAL search_path TO ds_live_render_demo_120k_d45470, public"))
        assert db.scalar(text("SHOW transaction_read_only")) == "on"
        counts = dict(db.execute(text("SELECT section,count(*) FROM articles GROUP BY section")).all())
        rows = db.execute(text("""
            SELECT section,id FROM (
                SELECT section,id,row_number() OVER (
                    PARTITION BY section ORDER BY md5(:seed || id), id
                ) AS rn FROM articles
            ) q WHERE rn <= 24 ORDER BY rn, md5(:seed || section), section LIMIT 240
        """), {"seed": SEED}).all()
        ids = [r.id for r in rows]
        articles = {}
        def fetch(keys):
            for row in db.execute(text("""
                SELECT id,title,description,left(body,1200) AS body,section,subsection,date
                FROM articles WHERE id=ANY(:ids)
            """), {"ids": keys}).mappings():
                articles[row.id] = dict(row)
        fetch(ids)
        save("sample", ids)
        save("counts", counts)
        save("articles", articles)
        pairs = []
        timing = []
        for key in ids[:60]:
            source = db.get(Article, key)
            result = _compute_live_article_recommendations(db, RecommendRequest(
                article_id=key, algorithm="v2", top_k=4, diversify=False, calibrate=False,
                as_of="2026-12-07T00:00:00Z"), source, time.perf_counter())
            recs = result["recommendations"]
            choices = [(r["article"]["id"], r["rank"], r["boosted_score"],
                        r["evidence"]["qualification"]) for r in recs[:3]]
            seen = {key, *(r["article"]["id"] for r in recs)}
            rejects = [i for i in result["retrieval_diagnostics"]["candidate_ids"] if i not in seen]
            if rejects:
                choices.append((rejects[len(rejects)//2], None, None, "retrieval_control"))
            timing.append(result["timings"])
            for cid, rank, score, tier in choices:
                pairs.append(dict(source=key, candidate=cid, rank=rank, score=score, tier=tier))
        fetch(sorted({p["candidate"] for p in pairs} - set(ids)))
        save("articles", articles)
        save("pairs", pairs)
        save("timings", timing)
        for scope in ("headline", "lead", "body"):
            start = time.perf_counter()
            pred = {i: extract_story_signals(articles[i]["title"],
                    articles[i]["description"] if scope != "headline" else "",
                    articles[i]["body"] if scope == "body" else "") for i in ids}
            save("baseline_" + scope, {"seconds":time.perf_counter()-start, "pred":pred})
        print(len(ids), len(pairs), len(articles))

if __name__ == "__main__":
    main()
