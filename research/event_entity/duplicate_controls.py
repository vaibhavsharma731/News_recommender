"""Supplement the random sources with verified-copy controls from a bounded recent slice."""
from difflib import SequenceMatcher
from sqlalchemy import text
from collect import Article, SessionLocal, engine, save
from db.repository import ArticleRepository

assert engine.url.host in {"localhost","127.0.0.1","::1"}
controls=[]
with SessionLocal() as db:
    db.execute(text("SET TRANSACTION READ ONLY"))
    db.execute(text("SET LOCAL search_path TO ds_live_render_demo_120k_d45470, public"))
    groups=db.execute(text("""
      WITH t AS MATERIALIZED (SELECT id,left(body,400) AS intro FROM articles
                             ORDER BY date DESC,id LIMIT 2400)
      SELECT array_agg(id ORDER BY id) FROM t WHERE length(intro)>200
      GROUP BY intro HAVING count(*)>1 ORDER BY min(id) LIMIT 8
    """)).scalars()
    for ids in groups:
        a,b=(db.get(Article,i) for i in ids[:2])
        ratio=SequenceMatcher(None,a.body.split(),b.body.split(),autojunk=False).ratio()
        candidates=ArticleRepository.retrieve_live_story_candidates(db,embedding=a.embedding,
            story_terms=a.story_terms,story_identifiers=a.story_identifiers,source_id=a.id,
            algorithm="v2",focus_lexical=True)
        controls.append(dict(kind="copy_probe",source=a.id,headline=a.title,candidate=b.id,
                             candidate_headline=b.title,body_token_sequence_ratio=ratio,
                             raw_rank=next((i for i,c in enumerate(candidates,1) if c["id"]==b.id),None),
                             reference="near_duplicate" if ratio>=.9 else "shared_opening_review",
                             status="provisional",split="supplemental"))
save("copy_controls",controls)
