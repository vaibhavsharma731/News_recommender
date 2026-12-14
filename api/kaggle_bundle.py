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
    "live_pipline_v2": "__init__ build checkpoints clustering datasets ingestion storage events evidence",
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


def build(role, run, split, *, relay=None, processing=False):
    if not re.fullmatch("[a-f0-9]{32}", run):
        raise ValueError("Invalid job ID")
    if relay and (role != "v2c" or split):
        raise ValueError("The HTTPS relay is only available for V2-C")
    archive = io.BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
        for folder, modules in MODULES.items():
            for name in modules.split():
                path = f"{folder}/{name}.py"
                out.write(DEPLOY.parent / path, path)
        out.write(DEPLOY.parent / "config.py", "config.py")
        out.write(DEPLOY / "kaggle_job.py", "run.py")
        if relay:
            out.write(DEPLOY / "kaggle_relay.py", "kaggle_relay.py")
        out.writestr("model.py", model_code(role))
    encoded = base64.b64encode(archive.getvalue()).decode("ascii")
    code = f"""import base64, io, os, subprocess, sys, tempfile, zipfile
with tempfile.TemporaryDirectory(prefix="newsrec-") as root:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as bundle:
        bundle.extractall(root)
    def required_secret(label):
        try:
            from kaggle_secrets import UserSecretsClient
            value = UserSecretsClient().get_secret(label)
            if value and value.strip():
                return value.strip()
        except Exception:
            pass
        raise RuntimeError("NEWSREC_MISSING_" + label) from None

    env = os.environ.copy()
    env.pop("DATABASE_URL", None)
    env.pop("NEWSREC_CACHED_DATABASE_URL", None)
    if {bool(relay)}:
        env["NEWSREC_RELAY_URL"] = {(relay or ("", ""))[0]!r}
        env["NEWSREC_RELAY_KEY"] = {(relay or ("", ""))[1]!r}
    else:
        env["DATABASE_URL"] = required_secret("NEWSREC_KAGGLE_DATABASE_URL")
        if {bool(split)}:
            env["NEWSREC_CACHED_DATABASE_URL"] = required_secret("NEWSREC_KAGGLE_CACHED_DATABASE_URL")
    if {bool(relay)}:
        import requests
        origin, route = env["NEWSREC_RELAY_URL"].rsplit("/v2c-", 1)
        gate = requests.post(origin + "/v2c-ready", headers={{"X-NewsRec-Route": route,
            "X-NewsRec-Run": {run!r}, "X-NewsRec-Key": env["NEWSREC_RELAY_KEY"]}},
            allow_redirects=False, timeout=(6, 40))
        if gate.status_code == 403:
            print("NewsRec cancelled or expired before startup.")
            raise SystemExit(0)
        if gate.status_code != 200:
            raise RuntimeError("NEWSREC_CHILD_EXIT_22")
    # db.__init__ imports pgvector before the worker can claim a job.
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
            "sqlalchemy>=2,<3", "psycopg2-binary", "pgvector", "python-dotenv", "psutil",
            "requests", "certifi"], timeout=75)
    except (subprocess.SubprocessError, OSError):
        raise RuntimeError("NEWSREC_SETUP_" + "PACKAGES") from None
    result = subprocess.run([sys.executable, "run.py", {role!r}, {run!r}], cwd=root, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    del env
    if result.returncode:
        raise RuntimeError("NEWSREC_CHILD_EXIT_" + str(result.returncode))
print("NewsRec job exited.")
"""
    if processing:
        if not relay:
            raise ValueError("AWS requires an HTTPS relay")
        return ("import torch\nif not torch.cuda.is_available(): raise RuntimeError('GPU unavailable')\n" + code).encode()
    # Kaggle's batch runner needs an explicit kernel even for a single Python cell.
    metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
    return json.dumps(dict(nbformat=4, nbformat_minor=4, metadata=metadata, cells=[
        dict(cell_type="code", source=code.splitlines(True), metadata={}, outputs=[], execution_count=None)
    ]))
