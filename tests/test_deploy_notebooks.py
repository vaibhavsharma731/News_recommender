"""Check the deploy layout and Colab startup without downloading models or opening tunnels."""
import json
import os
import sys
from types import SimpleNamespace

import pytest

from deploy.build_colab import HERE, PIPELINES, notebook


@pytest.mark.parametrize("folder", PIPELINES)
def test_pipeline_notebooks(folder):
    suffix, _, url = PIPELINES[folder]
    paths = {p.name for p in (HERE / folder).glob("*.ipynb")}
    assert paths == {f"kaggle_{suffix}.ipynb", f"colab_{suffix}.ipynb"}
    for name in paths:
        artifact = json.loads((HERE / folder / name).read_text(encoding="utf8"))
        cells = artifact["cells"]
        assert artifact["nbformat"] == 4
        assert len({cell["id"] for cell in cells}) == len(cells)
        for cell in cells:
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None and not cell["outputs"]
                compile("".join(cell["source"]), name, "exec")
        code = "".join(cells[1]["source"])
        assert '@app.post("/embed")' in code
        assert ('@app.post("/rerank")' in code) == (folder == "precomputation")
        assert ('@app.post("/process")' in code) == (folder != "precomputation")
        assert ('"v2c_version": 1' in code) == (folder == "live_v2c")
        if name.startswith("colab"):
            assert artifact == notebook(folder)
            assert "kaggle_secrets" not in code and "cloudflared" not in code
            assert url + "={tunnel_url}" in "".join(cells[-1]["source"])


@pytest.mark.parametrize("folder", PIPELINES)
def test_colab_worker_requires_opt_in_and_secret(monkeypatch, folder):
    startup = "".join(notebook(folder)["cells"][-1]["source"])
    monkeypatch.delenv("WORKER_TOKEN", raising=False)
    secrets = SimpleNamespace(get=lambda key: " ")
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(userdata=secrets))
    scope = {"os": os}
    exec(startup, scope)
    assert scope["START_WORKER"] is False
    assert "serve_worker" not in scope
    with pytest.raises(RuntimeError, match="WORKER_TOKEN"):
        exec(startup.replace("START_WORKER = False", "START_WORKER = True"), scope)
    secrets.get = lambda key: {"WORKER_TOKEN": " from-colab "}[key]
    assert scope["worker_secret"]() == "from-colab"
    monkeypatch.setenv("WORKER_TOKEN", " from-environment ")
    assert scope["worker_secret"]() == "from-environment"
