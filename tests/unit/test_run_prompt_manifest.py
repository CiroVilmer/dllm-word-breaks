import argparse
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run.py"


def load_run_script():
    spec = importlib.util.spec_from_file_location("run_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_chat_records_the_template_kwargs():
    module = load_run_script()
    args = argparse.Namespace(chat=True)
    assert module.prompt_manifest(args, {"enable_thinking": False}) == {
        "chat": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "system": None,
    }


def test_without_chat_no_template_kwargs_are_recorded():
    module = load_run_script()
    args = argparse.Namespace(chat=False)
    assert module.prompt_manifest(args, {"enable_thinking": False}) == {
        "chat": False,
        "chat_template_kwargs": {},
        "system": None,
    }
