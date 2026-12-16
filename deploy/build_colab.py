"""Generate standalone Colab notebooks from the three pipeline workers."""
import json
from pathlib import Path
from textwrap import indent


HERE = Path(__file__).resolve().parent
PIPELINES = {
    "precomputation": ("precomputation", "Precomputation", "PRECOMPUTE_MODEL_URL"),
    "live_pipeline": ("live_worker", "Live pipeline", "LIVE_MODEL_URL"),
    "live_v2c": ("live_v2c", "Live V2-C", "NEWSREC_V2C_WORKER_URL"),
}

INTRO = """# NewsRec · {name} · Google Colab

{task} Choose a GPU runtime if available. Run the notebook, then edit the example
batch to use your own approved text. Inference runs inside the notebook by default.
No database credentials or external connection to your app are needed.

**Optional dashboard connection**
Use a Linux x86-64 runtime you control that permits an HTTPS tunnel and has
`cloudflared` installed or permission to install it. Leave the last switch off
on free managed Colab. Check [Colab's usage rules](https://research.google.com/colaboratory/faq.html).

Set `WORKER_TOKEN` in Colab Secrets with notebook access or in the runtime environment.
Use the same value for `REMOTE_MODEL_TOKEN` on your laptop. Enable `START_WORKER` in
the last cell, run it and leave it running. Set `{url}` to the printed HTTPS URL,
then restart your local API. Stop the last cell when finished.
"""

PRECOMPUTE_EXAMPLE = """# Edit these headlines to embed articles and score related pairs.
headlines = ["Mumbai opens a new metro line", "Mumbai metro adds three stations"]
vectors = embed(EmbedRequest(texts=headlines), WORKER_TOKEN)["vectors"]
pairs = [[headlines[0], other] for other in headlines[1:]]
scores = rerank(RerankRequest(pairs=pairs), WORKER_TOKEN)["probabilities"]
print("Embedding dimensions", len(vectors[0]))
print("Pair scores", scores)
"""

V2C_EXAMPLE = """# Use unique article IDs and keep both text lists in article order.
article_ids = ["news-1", "news-2"]
headlines = ["Mumbai opens a new metro line", "Mumbai metro adds three stations"]
batch = ProcessRequest(ids=article_ids, embedding_texts=headlines, entity_texts=headlines,
                       embed=True, entities=True)
result = process(batch, TOKEN)
for key, vector, entities in zip(result["ids"], result["vectors"], result["entities"]):
    print(key, len(vector), "dimensions", [(e["text"], e["label"]) for e in entities])
"""

LIVE_EXAMPLE = """headlines = ["Mumbai opens a new metro line", "Mumbai metro adds three stations"]
vectors = embed(EmbedRequest(texts=headlines), TOKEN)["vectors"]
print("Embedding dimensions", len(vectors[0]))
"""

START = '''#@title Optional dashboard worker on a runtime you control
START_WORKER = False  #@param {type:"boolean"}

def worker_secret():
    value = os.getenv("WORKER_TOKEN", "").strip()
    if not value:
        try:
            from google.colab import userdata
            value = (userdata.get("WORKER_TOKEN") or "").strip()
        except Exception:
            raise RuntimeError("Set WORKER_TOKEN and grant notebook access in Secrets.") from None
    if not value:
        raise RuntimeError("A nonempty WORKER_TOKEN is required to start the worker.")
    return value

if START_WORKER:
'''


def cell(kind, name, content):
    if kind == "code":
        compile(content, name, "exec")
    result = {"id": name, "cell_type": kind, "metadata": {}, "source": content.splitlines(True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def without_block(source, first, after):
    """Fail generation if the worker changes its bootstrap boundaries."""
    start = source.index(first)
    end = source.index(after, start)
    return source[:start] + source[end:]


def notebook(folder):
    suffix, name, url = PIPELINES[folder]
    path = HERE / folder / f"kaggle_{suffix}.ipynb"
    artifact = json.loads(path.read_text(encoding="utf-8"))
    source = "".join(artifact["cells"][1]["source"])

    # Keep the model definitions and handlers verbatim. No server, installer
    # for the tunnel, or request for credentials runs during interactive use.
    if folder == "precomputation":
        token = "WORKER_TOKEN"
        task = "Generate BGE embeddings and score pairs with the cross-encoder."
        example = PRECOMPUTE_EXAMPLE
        source = source[:source.index("\nif not WORKER_TOKEN:\n    raise RuntimeError(")]
        source = without_block(source, "CLOUDFLARED =", "import numpy as np")
        source = source.replace(" & cloudflared", "")
    else:
        token = "TOKEN"
        task = "Generate BGE embeddings for Live articles."
        example = LIVE_EXAMPLE
        if folder == "live_v2c":
            task = "Generate BGE embeddings and GLiNER entities for the V2-C event index."
            example = V2C_EXAMPLE
        source = source[:source.index("# Verify real model inference")]
        source = source.replace("a Kaggle notebook", "a Colab notebook")
        source = source.replace("  Keep the final cell running.", "")

    source = without_block(source, f'{token} = os.getenv("WORKER_TOKEN"', "CUDA = torch.cuda.is_available()")
    source = source.replace("CUDA = torch.cuda.is_available()", f'{token} = ""\nCUDA = torch.cuda.is_available()')
    source = source.replace('DASH_PROVIDER = "kaggle"', 'DASH_PROVIDER = "colab"')
    if "kaggle_secrets" in source or "cloudflared" in source:
        raise ValueError(f"Check the {name} interactive cell for platform-specific startup")

    # Share the Live worker's dynamic port, shutdown and tunnel cleanup logic.
    live = (HERE / "kaggle_live_worker.py").read_text(encoding="utf-8")
    server = live[live.index("def run_tunnels("):]
    server = server.replace("LIVE_MODEL_URL=", url + "=").replace("Live worker", name + " worker")
    server = server.replace("serve_live_worker", "serve_worker")
    startup = START + indent(f"{token} = worker_secret()\nimport socket\nDASH_STOP.clear()\n" + server, "    ")
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                     "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            cell("markdown", "intro", INTRO.format(name=name, task=task, url=url)),
            cell("code", "models", source.rstrip() + "\n"),
            cell("code", "example", example),
            cell("code", "dashboard", startup),
        ],
    }


if __name__ == "__main__":
    for folder, (suffix, _, _) in PIPELINES.items():
        target = HERE / folder / f"colab_{suffix}.ipynb"
        target.write_text(json.dumps(notebook(folder), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
