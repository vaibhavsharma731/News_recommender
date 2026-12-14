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


def build(role, run, split, *, relay=None, colab_url=None):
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
    if colab_url:
        if role != "v2c" or split or relay or not colab_url.startswith("https://") or not colab_url.endswith("/v2c-direct"):
            raise ValueError("Colab requires managed V2-C direct access")
        return colab_notebook(encoded, run, colab_url)
    code = f"""import base64, io, os, subprocess, sys, tempfile, zipfile
from kaggle_secrets import UserSecretsClient
with tempfile.TemporaryDirectory(prefix="newsrec-") as root:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as bundle:
        bundle.extractall(root)
    def required_secret(label):
        try:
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
    # Kaggle's batch runner needs an explicit kernel even for a single Python cell.
    metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
    return json.dumps(dict(nbformat=4, nbformat_minor=4, metadata=metadata, cells=[
        dict(cell_type="code", source=code.splitlines(True), metadata={}, outputs=[], execution_count=None)
    ]))


def colab_notebook(encoded, run, url):
    """A user-started CSV import. The one-use key stays outside the notebook."""
    check = """import subprocess, sys
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True) if __import__("shutil").which("nvidia-smi") else None
if not gpu or gpu.returncode or not gpu.stdout.strip():
    raise RuntimeError("Select Runtime > Change runtime type > T4 GPU and run again.")
print(gpu.stdout.strip())
"""
    code = f"""import base64, getpass, io, os, re, tempfile, zipfile, requests

def import_csv():
    run = {run!r}
    url = {url!r}
    import subprocess, sys
    subprocess.check_call([sys.executable, "-c", "import torch; torch.zeros(1, device='cuda')"])
    key = getpass.getpass("Paste the one-time code from Computation: ").strip()
    if not re.fullmatch("[a-f0-9]{{64}}", key):
        raise ValueError("Invalid code format.")
    gate = requests.post(url.rsplit("/", 1)[0] + "/v2c-ready",
        headers={{"X-NewsRec-Route":"direct", "X-NewsRec-Run":run, "X-NewsRec-Key":key}},
        timeout=(8, 60), allow_redirects=False)
    if gate.status_code != 200:
        raise RuntimeError("Check the code, pickup deadline and Worker A power in Computation.")
    print("Preparing the V2-C import. Leave this cell running.")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sqlalchemy>=2,<3",
        "psycopg2-binary", "pgvector", "python-dotenv", "psutil", "requests", "certifi"], timeout=120)
    with tempfile.TemporaryDirectory(prefix="newsrec-") as root:
        with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as bundle:
            bundle.extractall(root)
        env = {{k:v for k,v in os.environ.items() if k in
               ("HOME","PATH","LANG","LD_LIBRARY_PATH","TMPDIR","VIRTUAL_ENV","CUDA_VISIBLE_DEVICES")}}
        env.update(NEWSREC_RELAY_URL=url, NEWSREC_RELAY_KEY=key, NEWSREC_COLAB_IMPORT="1",
                   WORKER_EMBED_BATCH="32", WORKER_ENTITY_BATCH="8")
        with subprocess.Popen([sys.executable, "-u", "run.py", "v2c", run], env=env, cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as proc:
            try:
                for line in proc.stdout:
                    if line.startswith("NEWSREC_PROGRESS "):
                        print(line[17:].strip(), flush=True)
                status = proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
        if status:
            raise RuntimeError({{23:"Temporary RDS access failed. Revoke this job before retrying.",
                                20:"RDS TLS verification failed.", 21:"Database connection failed."}}.get(
                                status, "Import interrupted or failed. Check Computation."))
        print("Check publication in Computation. Disconnect and delete this Colab runtime.")
import_csv()
"""
    intro = ("# NewsRec Live V2-C | One CSV to RDS\n"
             "Choose a GPU runtime, run both cells and enter the matching code privately. "
             "This notebook is bound to one upload. No public tunnel. Disconnect the runtime when done.")
    cells = [dict(cell_type="markdown", metadata={}, source=intro.splitlines(True))]
    for source in (check, code):
        compile(source, "colab.py", "exec")
        cells.append(dict(cell_type="code", metadata={}, source=source.splitlines(True), outputs=[], execution_count=None))
    return json.dumps(dict(nbformat=4, nbformat_minor=4, cells=cells, metadata={
        "accelerator":"GPU", "kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}}))
