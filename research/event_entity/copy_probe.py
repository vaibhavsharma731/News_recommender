"""Find potential copies within the raw V2 candidate window, before deduplication."""
from difflib import SequenceMatcher
import json
import re

from sqlalchemy import text
from collect import WORK, engine, SessionLocal, Article, save
from db.repository import ArticleRepository
from src.duplicates import duplicate_keys

keys=json.loads((WORK/"sample.json").read_text())[:60]
assert engine.url.host in {"localhost","::1","127.0.0.1"}
results=[]
with SessionLocal() as db:
    db.execute(text("SET TRANSACTION READ ONLY"))
    db.execute(text("SET LOCAL search_path TO ds_live_render_demo_120k_d45470,public"))
    for key in keys:
        a=db.get(Article,key)
        candidates=ArticleRepository.retrieve_live_story_candidates(db,embedding=a.embedding,
            story_terms=a.story_terms,story_identifiers=a.story_identifiers,source_id=key,
            algorithm="v2",focus_lexical=True)
        for c in candidates:
            if c["id"]==key:continue
            similarity=SequenceMatcher(None,a.title.lower(),c["title"].lower()).ratio()
            common=duplicate_keys(a.to_dict()) & duplicate_keys(c)
            l=set(re.findall(r"\w+",(a.description or "").lower()))
            r=set(re.findall(r"\w+",(c["description"] or "").lower()))
            overlap=len(l&r)/max(1,len(l|r))
            if common or similarity>=.70 or overlap>=.8:
                results.append(dict(source=key,candidate=c["id"],headline=c["title"],
                                    title_ratio=similarity,lead_overlap=overlap,canonical=bool(common)))
save("copy_probe",results)
print(len(results))
