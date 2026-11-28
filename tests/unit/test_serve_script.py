import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "serve.py"


def load_serve_script():
    spec = importlib.util.spec_from_file_location("serve_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_serve_binds_only_to_loopback_on_port_8000_by_default():
    module = load_serve_script()
    assert module.HOST == "127.0.0.1"
    args = module.build_parser().parse_args([])
    assert args.port == 8000
    assert args.runs_dir.name == "runs"


def test_chat_is_off_by_default():
    module = load_serve_script()
    args = module.build_parser().parse_args([])
    assert args.chat_model is None
    assert args.chat_dir.parts[-2:] == ("runs", "chat")


def test_chat_model_mounts_the_chat_routes_without_loading_a_model(monkeypatch, tmp_path):
    module = load_serve_script()
    served = {}
    monkeypatch.setattr(module.uvicorn, "run", lambda app, **kw: served.update(app=app, **kw))
    module.main(["--chat-model", "fast-dllm-v2-1.5b", "--chat-dir", str(tmp_path)])
    assert served["host"] == "127.0.0.1"
    assert "/api/chat/conversations" in served["app"].openapi()["paths"]


def test_unknown_chat_model_is_refused(tmp_path):
    import pytest

    module = load_serve_script()
    with pytest.raises(SystemExit):
        module.main(["--chat-model", "no-such-model", "--chat-dir", str(tmp_path)])


def test_nemotron_chat_models_are_refused(tmp_path):
    import pytest

    module = load_serve_script()
    for key in ("nemotron-labs-diffusion-3b", "nemotron-labs-diffusion-3b-ar"):
        with pytest.raises(SystemExit, match="cannot be served"):
            module.main(["--chat-model", key, "--chat-dir", str(tmp_path)])
