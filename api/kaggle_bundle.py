"""Build a private, one-run notebook from reviewed source files only."""
import base64
import io
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile

from api.kaggle_provider import DEPLOY, notebook

MODULES = {
    "api": "__init__ editor_routes model_routes",
    "db": ("__init__ connection dataset_repository entities job_cancel kaggle_queue live_bm25 "
           "live_readiness models monitoring_repository pipeline repository runtime_settings"),
    "src": ("__init__ calibration compute_control data_loader duplicates entities evidence "
            "experimental_ranker inference_cache live_features model_registry recommender reranker "
            "retrieval scoring story_signals taxonomy"),
    "monitoring": "__init__ resource_monitor stage_timer",
    "live_pipline_v2": "__init__ build clustering ingestion storage events evidence",
}


def model_code(role):
    source = "".join(json.loads(notebook(role, "kaggle"))["cells"][1]["source"])
    if role == "precompute":
        source = source[:source.index("CLOUDFLARED =")] + source[source.index("import numpy as np"):]
        end = '    return {"stopping": True}'
        source = source[:source.index(end) + len(end)]
    else:
        source = source[:source.index("def run_tunnels(")]
    # The executor handles dependency installation after claiming the job.
    source = source[:source.index("subprocess.check_call(")] + source[source.index("import numpy as np"):]
    compile(source, "model.py", "exec")
    return source


def build(role, run, split):
    if not re.fullmatch("[a-f0-9]{32}", run):
        raise ValueError("Invalid job ID")
    archive = io.BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
        for folder, modules in MODULES.items():
            for name in modules.split():
                path = f"{folder}/{name}.py"
                out.write(DEPLOY.parent / path, path)
        out.write(DEPLOY.parent / "config.py", "config.py")
        out.write(DEPLOY / "kaggle_job.py", "run.py")
        out.writestr("model.py", model_code(role))
    encoded = base64.b64encode(archive.getvalue()).decode("ascii")
    code = f"""import base64, io, os, subprocess, sys, tempfile, zipfile
from kaggle_secrets import UserSecretsClient
with tempfile.TemporaryDirectory(prefix="newsrec-") as root:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as bundle:
        bundle.extractall(root)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "sqlalchemy>=2,<3", "psycopg2-binary", "python-dotenv", "psutil"], timeout=75)
    env = os.environ.copy()
    secrets = UserSecretsClient()
    env["DATABASE_URL"] = secrets.get_secret("NEWSREC_KAGGLE_DATABASE_URL")
    env.pop("NEWSREC_CACHED_DATABASE_URL", None)
    if {bool(split)}:
        env["NEWSREC_CACHED_DATABASE_URL"] = secrets.get_secret("NEWSREC_KAGGLE_CACHED_DATABASE_URL")
    result = subprocess.run([sys.executable, "run.py", {role!r}, {run!r}], cwd=root, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    del env
    if result.returncode:
        raise RuntimeError("NewsRec job failed. Check dashboard phase, database access, GPU and secret grants.")
print("NewsRec job exited.")
"""
    return json.dumps(dict(nbformat=4, nbformat_minor=4, metadata={}, cells=[
        dict(cell_type="code", source=code.splitlines(True), metadata={}, outputs=[], execution_count=None)
    ]))
