"""Run an offline encoder or extractor trial against the frozen Indian Express sample."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "scratch/entity_run"
LAB = ROOT / "scratch/v2lab"
HERE = Path(__file__).parent
LABELS = ["person", "organization", "location", "political party", "company", "product",
          "government scheme", "legislation", "legal case", "sports team", "tournament",
          "date", "acronym", "event"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def extract(model, texts, threshold):
    predictions = model.batch_extract_entities(texts, LABELS, batch_size=4, threshold=threshold,
                                              include_spans=True, include_confidence=True)
    for row in predictions:
        spans = [(e["start"], e["end"], label, e["text"], float(e["confidence"]))
                 for label, spans in row["entities"].items() for e in spans]
        yield {"entities": sorted(spans)}


def baseline(model, texts, threshold):
    for row in model.inference(texts, LABELS, batch_size=4, threshold=threshold):
        yield {"entities": [(e["start"], e["end"], e["label"], e["text"], float(e["score"]))
                            for e in row]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["gliner", "small", "base", "multi", "bge", "mini", "harvard"])
    parser.add_argument("folder", type=Path, help="Local model snapshot")
    parser.add_argument("--sweep", action="store_true", help="Keep headline predictions from 0.35")
    parser.add_argument("--leads-only", action="store_true", help="Refresh titles + summaries at 0.50")
    parser.add_argument("--archive", type=Path, help="Encode validation and diagnostic title + summary")
    args = parser.parse_args()
    if args.sweep and args.leads_only:
        parser.error("Choose headlines or leads")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    LAB.mkdir(parents=True, exist_ok=True)
    articles = read(INPUT / "articles.json")
    leads = {key: " ".join(filter(None, (a["title"], a["description"])))
             for key, a in articles.items()}
    folder = str(args.folder.resolve())
    if args.name in ("bge", "mini", "harvard"):
        from sentence_transformers import SentenceTransformer
        suffix = ""
        if args.archive:
            import io
            from zipfile import ZipFile
            from research.event_entity.evaluate_v2_archive import table
            with ZipFile(args.archive) as outer:
                with ZipFile(io.BytesIO(outer.read("level2_preparation.zip"))) as prep:
                    leads = {r[k+"_id"]: " ".join(filter(None, [r[k+"_title"], r[k+"_description"]]))
                             for r in table(prep, "blind_pair_review") if r["split"] in {"val", "test"}
                             for k in ["source", "candidate"]}
            suffix = "_fixed"
        model = SentenceTransformer(folder, device="cpu", local_files_only=True, trust_remote_code=False)
        texts = list(leads.values())
        model.encode(texts[:4])
        start = time.perf_counter()
        vectors = model.encode(texts, batch_size=16, normalize_embeddings=True)
        seconds = time.perf_counter() - start
        np.savez(LAB / f"{args.name}{suffix}.npz", id=list(leads), vec=vectors, seconds=seconds)
        print(args.name, vectors.shape, seconds)
        return

    if args.name == "gliner":
        from gliner import GLiNER
        model = GLiNER.from_pretrained(folder, local_files_only=True)
        predict = baseline
    else:
        from gliner2 import AutoExtractor
        model = AutoExtractor.from_pretrained(folder, map_location="cpu", local_files_only=True)
        predict = extract
    model.eval()
    headlines = {key: articles[key]["title"] for key in read(HERE / "headline_reference.json")}
    runs = [("sweep", headlines)] if args.sweep else [("headline", headlines), ("lead", leads)]
    if args.leads_only:
        runs = [("lead", leads)]
    for scope, rows in runs:
        start = time.perf_counter()
        cpu = time.process_time()
        output_rows = predict(model, list(rows.values()), .35 if args.sweep else .5)
        predictions = dict(zip(rows, output_rows, strict=True))
        report = dict(n=len(rows), seconds=time.perf_counter()-start, cpu=time.process_time()-cpu)
        output = LAB / f"{args.name}_{scope}"
        output.with_suffix(".json").write_text(json.dumps(predictions), encoding="utf8")
        output.with_suffix(".stats").write_text(json.dumps(report), encoding="utf8")
        print(args.name, scope, report, flush=True)


if __name__ == "__main__":
    main()
