import importlib.util
import sys
from pathlib import Path

import pytest
import requests
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

ROOT = Path(__file__).resolve().parents[2]


def _Resp(status_code):
    response = requests.Response()
    response.status_code = status_code
    response.request = requests.Request("GET", "https://huggingface.co").prepare()
    return response


def _load():
    spec = importlib.util.spec_from_file_location(
        "download_models", ROOT / "scripts/download_models.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _http_error(status):
    return HfHubHTTPError(f"{status} Client Error", response=_Resp(status))


def _gated():
    return GatedRepoError("gated", response=_Resp(403))


@pytest.mark.parametrize("make_error", [lambda: _http_error(401), lambda: _http_error(403), _gated])
def test_download_gated_message_401_403(monkeypatch, capsys, make_error):
    module = _load()

    def boom(**_kwargs):
        raise make_error()

    monkeypatch.setattr(module, "snapshot_download", boom)
    monkeypatch.setattr(sys, "argv", ["download_models.py", "llama-3-8b-instruct-ar"])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert module.GATED_HINT in err
    assert "Traceback" not in err
    assert "meta-llama/Meta-Llama-3-8B-Instruct" in module.GATED_HINT
    assert "request access" in module.GATED_HINT and "HF_TOKEN" in module.GATED_HINT
    assert "\n" not in module.GATED_HINT


def test_other_http_errors_propagate(monkeypatch):
    module = _load()

    def boom(**_kwargs):
        raise _http_error(500)

    monkeypatch.setattr(module, "snapshot_download", boom)
    monkeypatch.setattr(sys, "argv", ["download_models.py", "qwen3-0.6b-ar"])
    with pytest.raises(HfHubHTTPError):
        module.main()


def test_download_no_default_selection(monkeypatch, capsys):
    module = _load()
    calls = []
    monkeypatch.setattr(module, "snapshot_download", lambda **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", ["download_models.py"])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    assert calls == []
