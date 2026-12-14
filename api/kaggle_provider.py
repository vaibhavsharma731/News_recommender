"""Small, version-pinned Kaggle adapter. Credentials never enter notebook source."""
import json
import os
import re
from contextlib import contextmanager
from datetime import timezone
from pathlib import Path

from requests.adapters import HTTPAdapter

NOTEBOOKS = {
    "precompute": ("precomputation", "precomputation", "NewsRec Precomputation"),
    "live": ("live_pipeline", "live_worker", "NewsRec Live"),
    "v2c": ("live_v2c", "live_v2c", "NewsRec Live V2C"),
}
DEPLOY = Path(__file__).resolve().parents[1] / "deploy"


def owner():
    name = os.getenv("KAGGLE_USERNAME", "").strip().lower()
    return name if re.fullmatch(r"[a-z0-9_-]{2,64}", name) else ""


def configured():
    return bool(owner() and os.getenv("KAGGLE_API_TOKEN", "").strip())


def title(role, worker="a"):
    return NOTEBOOKS[role][2] + (" B" if worker == "b" else "")


def slug(role, worker="a"):
    return title(role, worker).lower().replace(" ", "-")


def notebook(role, provider, run="", callback=""):
    folder, name, _ = NOTEBOOKS[role]
    path = DEPLOY / folder / f"{provider}_{name}.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = "".join(nb["cells"][1]["source"])
    for key, value in (("DASH_RUN", run), ("DASH_CALLBACK", callback)):
        old = f'{key} = ""'
        if code.count(old) != 1:
            raise ValueError("Update notebook protocol")
        code = code.replace(old, f"{key} = {json.dumps(value)}")
    nb["cells"][1]["source"] = code.splitlines(True)
    if provider == "colab" and run:
        # The managed download is explicitly for self-hosted runtimes.
        nb["cells"][0]["source"] = [
            "# NewsRec paired worker on your own runtime\n",
            "Use only on a runtime you control which permits HTTPS tunnels. "
            "Do not run this file on managed Colab. Set WORKER_TOKEN and run all cells. "
            "End your runtime in Colab after the job. Keep this one-time file private.\n",
        ]
        last = "".join(nb["cells"][-1]["source"])
        if "START_WORKER = False" not in last:
            raise ValueError("Update Colab startup")
        nb["cells"][-1]["source"] = last.replace("START_WORKER = False", "START_WORKER = True").splitlines(True)
    return json.dumps(nb, ensure_ascii=False)


class BoundedAdapter(HTTPAdapter):
    def send(self, request, **kwargs):
        kwargs["timeout"] = (5, 18)
        return super().send(request, **kwargs)


@contextmanager
def client():
    from kagglesdk.kaggle_client import KaggleClient
    if not configured():
        raise ValueError("Configure Kaggle")
    with KaggleClient(api_token=os.environ["KAGGLE_API_TOKEN"].strip()) as sdk:
        sdk.http_client()._init_session().mount("https://", BoundedAdapter())
        yield sdk.kernels.kernels_api_client


def quota():
    with client() as api:
        data = api.get_accelerator_quota_statistics()
    gpu = data.gpu_quota
    if gpu is None or gpu.total_time_allowed is None:
        raise ValueError("No GPU quota report")
    total, used, reserved = [int(v.total_seconds()) if v is not None else 0
                             for v in (gpu.total_time_allowed, gpu.time_used, gpu.time_reserved)]
    refresh = data.quota_refresh_time
    if refresh and refresh.tzinfo is None:
        refresh = refresh.replace(tzinfo=timezone.utc)
    return dict(total=total, used=used, reserved=reserved, available=max(0, total-used-reserved),
                refresh=refresh.isoformat() if refresh else None)


def submit(role, run, minutes, prepare=False, callback='', *, job=None, check_only=False, relay=None, worker="a"):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    req = ApiSaveKernelRequest()
    req.slug = f"{owner()}/{slug(role, worker)}"
    req.new_title = title(role, worker)
    req.language, req.kernel_type = "python", "notebook"
    req.is_private = req.enable_internet = True
    req.enable_gpu = not check_only
    if job is None:
        req.text = notebook(role, "kaggle", run, callback)
    else:
        from api.kaggle_bundle import build
        req.text = build(role, run, job, relay=relay)

    if not check_only:
        req.machine_shape = "NvidiaTeslaT4"
    req.session_timeout_seconds = minutes * 60
    req.kernel_execution_type = (KernelExecutionType.QUICK_SAVE if prepare else
                                 KernelExecutionType.SAVE_AND_RUN_ALL)
    with client() as api:
        response = api.save_kernel(req)
    if response.error or (not prepare and not response.version_number):
        raise ValueError("Kaggle did not accept the run")
    return response.version_number


def version_request(cls, role, version, worker="a"):
    req = cls()
    req.user_name, req.kernel_slug = owner(), slug(role, worker)
    req.version_label = f"v{version}"
    return req


def status(role, version, worker="a"):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    with client() as api:
        req = version_request(ApiGetKernelSessionStatusRequest, role, version, worker)
        return api.get_kernel_session_status(req).status.name


def startup_failure(role, version, worker="a"):
    """Only return fixed guidance. Raw Kaggle output may contain secrets."""
    markers = {
        "NEWSREC_MISSING_NEWSREC_KAGGLE_DATABASE_URL":
            "Enable NEWSREC_KAGGLE_DATABASE_URL in this notebook’s Kaggle Secrets, then retry.",
        "NEWSREC_MISSING_NEWSREC_KAGGLE_CACHED_DATABASE_URL":
            "Enable NEWSREC_KAGGLE_CACHED_DATABASE_URL in this notebook’s Kaggle Secrets.",
        "NEWSREC_SETUP_PACKAGES": "Kaggle could not install database packages. Check notebook internet access.",
        "NEWSREC_CHILD_EXIT_20": "Check the PostgreSQL URL and TLS certificate for the Kaggle database.",
        "NEWSREC_CHILD_EXIT_21": "Check access to the primary database, including the network, login and queue permissions.",
        "NEWSREC_CHILD_EXIT_22": "Kaggle could not reach the V2-C job. Check the public HTTPS API origin, power and Render logs.",
        "NEWSREC_CHILD_EXIT_23": "Direct V2-C startup failed. Check notebook internet access, the dedicated security group and writer permissions.",
        "No kernel name found": "The notebook needs a Python 3 kernel. Submit a new job from Computation.",
    }
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    with client() as api:
        req = version_request(ApiListKernelSessionOutputRequest, role, version, worker)
        raw = api.list_kernel_session_output(req).log or ""
    return next((hint for marker, hint in markers.items() if marker in raw), None)


def live_logs(role, version):
    from time import monotonic
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionLogsStreamRequest
    with client() as api:
        req = version_request(ApiGetKernelSessionLogsStreamRequest, role, version)
        req.wait_for_logs_url_seconds = 3
        with api.get_kernel_session_logs_stream(req) as response:
            start = monotonic()
            raw = ""
            for line in response.iter_lines(chunk_size=256):
                raw += line.decode("utf8", errors="replace") + "\n"
                if (".trycloudflare.com" in raw and parse_logs(role, raw)[0]) or len(raw) > 1_000_000 or monotonic() - start > 12:
                    break
            return parse_logs(role, raw)


def logs(role, version):
    try:
        url, markers = live_logs(role, version)
        if url or markers:
            return url, markers
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    with client() as api:
        req = version_request(ApiListKernelSessionOutputRequest, role, version)
        raw = api.list_kernel_session_output(req).log or ""
    return parse_logs(role, raw)


def parse_logs(role, raw):
    # Never forward arbitrary notebook output (including private URLs) to the browser.
    label = {"precompute": "REMOTE_MODEL_URL", "live": "LIVE_MODEL_URL",
             "v2c": "NEWSREC_V2C_WORKER_URL"}[role]
    urls = re.findall(label + r"=(https://[a-z0-9-]+\.trycloudflare\.com)\b", raw)
    markers = {
        "WORKER_TOKEN": "Check access to WORKER_TOKEN if startup fails",
        "Warming up BGE": "Warming up the models",
        "Replicas ready": "Precompute replicas ready",
        "CUDA out of memory": "GPU memory exhausted",
        "Traceback (most recent": "Notebook error. Open the private execution log",
        label + "=": "Worker address published",
    }
    return (urls[-1] if urls else ""), [v for k, v in markers.items() if k in raw]
