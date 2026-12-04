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


def test_chat_stub_uses_its_own_store_by_default(tmp_path):
    """`--chat-stub` chats go to `runs/chat-stub` unless `--chat-dir` says otherwise."""
    module = load_serve_script()
    args = module.build_parser().parse_args(["--chat-stub"])
    assert module.chat_dir_for(args).parts[-2:] == ("runs", "chat-stub")
    args = module.build_parser().parse_args(["--chat-stub", "--chat-dir", str(tmp_path)])
    assert module.chat_dir_for(args) == tmp_path
    args = module.build_parser().parse_args([])
    assert module.chat_dir_for(args).parts[-2:] == ("runs", "chat")


def test_chat_stub_info_says_stub(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from tests.support.serving_fakes import FakeBackend

    module = load_serve_script()
    served = {}
    monkeypatch.setattr(module.uvicorn, "run", lambda app, **kw: served.update(app=app, **kw))
    monkeypatch.setattr(module, "stub_backend", lambda delay_s: FakeBackend())
    module.main(["--chat-stub", "--chat-dir", str(tmp_path)])
    info = TestClient(served["app"]).get("/api/chat/info").json()
    assert info["stub"] is True and info["model_key"] == "fast-dllm-v2-1.5b"


def test_chat_stub_and_chat_model_are_exclusive(tmp_path):
    import pytest

    module = load_serve_script()
    with pytest.raises(SystemExit):
        module.main(
            ["--chat-stub", "--chat-model", "fast-dllm-v2-1.5b", "--chat-dir", str(tmp_path)]
        )
