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
