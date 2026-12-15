"""Generate the V2-C notebook from the maintained Live GPU code without changing Live."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE / "live_v2c" / "kaggle_live_v2c.ipynb"
INTRO = """# NewsRec · Live V2-C
Use a private notebook with Internet enabled and a GPU. Two T4s can run the models concurrently.
Attach a Kaggle secret named `WORKER_TOKEN` matching the laptop's `REMOTE_MODEL_TOKEN`.
Keep this cell running and configure its printed HTTPS URL as `NEWSREC_V2C_WORKER_URL` locally,
or connect the URL in System settings under Live worker.

Open **Computation → Backend processing → Live V2-C** on the laptop and choose the CSV. The laptop sends batched article
IDs and text to this worker. BGE and GLiNER run here. PostgreSQL, event groups, ranking and
evidence stay on the laptop. Never paste database credentials or the token into this notebook.
"""


def notebook():
    source = (HERE / "kaggle_live_worker.py").read_text(encoding="utf-8")
    replacements = [
        ('DASH_ROLE = "live"', 'DASH_ROLE = "v2c"'),
        ("NewsRec live worker notebook source.", "NewsRec Live V2-C worker."),
        ("ranking runs on the API using PostgreSQL search", "ranking runs on the V2-C API"),
        ('''try:
    import gliner  # noqa: F401
    import sentencepiece  # noqa: F401
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                           "gliner==0.2.30", "sentencepiece", "protobuf"])''',
         '''subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                       "gliner==0.2.30", "sentencepiece", "protobuf"])'''),
        ("return m.batch_predict_entities(", "return m.inference("),
        ("CUDA = torch.cuda.is_available()", '''TOKEN = TOKEN.strip()
if not TOKEN:
    raise RuntimeError("Attach WORKER_TOKEN in Kaggle Secrets before starting V2-C")
CUDA = torch.cuda.is_available()'''),
        ('"worker_role": "live",', '"worker_role": "live", "v2c_version": 1,'),
        ("    # Independent texts per stage:", '''    if not req.ids or len(set(req.ids)) != len(req.ids) or not all(req.ids):
        raise HTTPException(400, "V2-C requires unique article IDs")
    # Independent texts per stage:'''),
        ("LIVE_MODEL_URL={tunnel_url}", "NEWSREC_V2C_WORKER_URL={tunnel_url}"),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"Review Live worker change near {old!r}")
        source = source.replace(old, new)
    compile(source, str(TARGET), "exec")
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "cells": [{"id": "intro", "cell_type": "markdown", "metadata": {},
                       "source": INTRO.splitlines(True)},
                      {"id": "worker", "cell_type": "code", "execution_count": None,
                       "metadata": {}, "outputs": [], "source": source.splitlines(True)}]}


if __name__ == "__main__":
    TARGET.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
