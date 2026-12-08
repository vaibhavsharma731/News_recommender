"""Run once per model with the isolated Python interpreter, after collect.py."""
import json
import os
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
work = ROOT / "scratch/entity_run"
os.environ.update(HF_HOME=str(ROOT / "scratch/entity_hf"), HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
name = sys.argv[1]
articles = json.loads((work / "articles.json").read_text(encoding="utf8"))
sample = json.loads((work / "sample.json").read_text())
labels = ["person", "organization", "location", "political party", "company", "product",
          "government scheme", "legislation", "legal case", "sports team", "tournament",
          "date", "acronym", "event"]
if name == "gliner":
    import torch
    from gliner import GLiNER
    torch.set_num_threads(4)
    folder = next((ROOT / "scratch/entity_hf/hub/models--urchade--gliner_small-v2.1/snapshots").iterdir())
    start = time.perf_counter()
    model = GLiNER.from_pretrained(str(folder), local_files_only=True)
else:
    import spacy
    start = time.perf_counter()
    model = spacy.load(name)
    folder = model.path
stats = {"load_s":time.perf_counter()-start,
         "bytes":sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())}

def extract(texts):
    if name == "gliner":
        for ents in model.inference(texts, labels, batch_size=4, threshold=0.5):
            yield {"entities":[(e["start"],e["end"],e["label"],e["text"]) for e in ents]}
    else:
        for doc in model.pipe(texts, batch_size=16):
            yield {"entities":[(e.start_char,e.end_char,e.label_,e.text) for e in doc.ents],
                   "actions":sorted({t.lemma_.lower() for t in doc if t.pos_=="VERB"}),
                   "participants":[n.text for n in doc.noun_chunks if n.root.dep_ in {"nsubj","nsubjpass","dobj"}][:10],
                   "phrases":[n.text for n in doc.noun_chunks if n.root.head.pos_=="VERB"][:10]}

if sys.argv[2:] == ["challenge"]:
    rows=json.loads(sys.stdin.buffer.read())
    predictions=dict(zip(rows,extract(list(rows.values())),strict=True))
    (work/f"{name}_challenge.json").write_text(json.dumps(predictions,ensure_ascii=False),encoding="utf8")
    sys.exit(0)

if sys.argv[2:] == ["full"]:
    texts = json.loads(sys.stdin.buffer.read())
    # Preserve complete input while respecting the transformer's token budget.
    # Windows of at most 100 whitespace tokens avoid typical 384-subtoken truncation.
    chunks = [" ".join(words[i:i+100]) for t in texts for words in [t.split()]
              for i in range(0,len(words),100)] if name=="gliner" else texts
    start = time.perf_counter()
    for _ in extract(chunks):
        pass
    stats.update(n=len(texts),chunks=len(chunks),chars=sum(map(len,texts)),
                 seconds=time.perf_counter()-start,peak_rss=psutil.Process().memory_info().peak_wset)
    (work / f"{name}_full.json").write_text(json.dumps(stats))
    sys.exit(0)

for scope, ids in [("headline",sample), ("lead",sample), ("body",sample[:24]),
                   ("candidate",[i for i in articles if i not in set(sample)])]:
    texts = []
    for key in ids:
        row = articles[key]
        parts = [row["title"]]
        if scope != "headline":
            parts.append(row["description"])
        if scope == "body":
            parts.append(row["body"])
        texts.append(" ".join(filter(None, parts)))
    start = time.perf_counter()
    features = dict(zip(ids,extract(texts), strict=True))
    stats[scope] = {"n":len(ids), "seconds":time.perf_counter()-start,
                    "json_bytes":sum(len(json.dumps(f,ensure_ascii=False,separators=(",",":")).encode()) for f in features.values())}
    stats["peak_rss"] = psutil.Process().memory_info().peak_wset
    (work / f"{name}_{scope}.json").write_text(json.dumps(features,ensure_ascii=False),encoding="utf8")
    (work / f"{name}_stats.json").write_text(json.dumps(stats))
