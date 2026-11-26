import importlib.util
import json
from pathlib import Path

from fastapi.testclient import TestClient

from dllm_planners.api.app import create_app
from tests.support.agent_fakes import make_server
from tests.support.scripted_chat import ScriptedChatModel, call

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "agent.py"


def load():
    spec = importlib.util.spec_from_file_location("agent_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_defaults():
    parser = load().build_parser()
    args = parser.parse_args(["run", "--task", "q"])
    assert args.base_url == "http://127.0.0.1:8000"
    assert args.model == "qwen2.5-7b-instruct-ar"
    assert args.sessions_dir.parts[-2:] == ("runs", "agent-sessions")
    assert (args.max_turns, args.free_generations) == (12, 3)
    assert (args.max_generations, args.max_gpu_s, args.yes) == (20, 600.0, False)
    ev = parser.parse_args(["eval"])
    assert ev.tasks.parts[-3:] == ("configs", "agent_eval", "tasks.yaml") and ev.only is None


def test_run_writes_session_files(tmp_path):
    http, worker = make_server(tmp_path)
    model = ScriptedChatModel(["Plan.\n" + call("list_planners"), "The planners are listed."])
    try:
        out = load().main(
            ["run", "--task", "Which planners?", "--sessions-dir", str(tmp_path / "s")],
            model=model,
            http=http,
        )
    finally:
        worker.stop()
    session = Path(out["sessions"][0])
    assert session.parent == tmp_path / "s" and session.name.endswith("-adhoc")
    assert {p.name for p in session.iterdir()} == {"transcript.jsonl", "calls.jsonl", "answer.md"}
    assert "The planners are listed." in (session / "answer.md").read_text(encoding="utf-8")
    start = json.loads((session / "transcript.jsonl").read_text().splitlines()[0])
    assert start["kind"] == "start" and start["approve"] == "cli"


def test_eval_writes_grades(tmp_path):
    http = TestClient(create_app(tmp_path / "runs"))
    model = ScriptedChatModel(
        [
            "Plan.\n" + call("read_results", {"experiment": "cp4-dllm-mgsm"}),
            "Yes: Spanish 1.76 vs English 2.25 (ptau0.9-b16), measured.\nANSWER: yes",
        ]
    )
    out = load().main(
        ["eval", "--only", "cp4-pard-language-gap", "--sessions-dir", str(tmp_path / "s"), "--yes"],
        model=model,
        http=http,
    )
    grades = json.loads(Path(out["grades"]).read_text(encoding="utf-8"))
    assert [g["task_id"] for g in grades] == ["cp4-pard-language-gap"]
    assert grades[0]["passed"] is True
    assert (Path(out["sessions"][0]) / "transcript.jsonl").exists()


def test_model_is_never_downloaded_without_the_flag(monkeypatch, tmp_path):
    from dllm_planners.agents import hf_chat

    made = []

    class Spy:
        def __init__(self, key, **kwargs):
            made.append(kwargs)
            raise SystemExit(0)

    monkeypatch.setattr(hf_chat, "HFChatModel", Spy)
    module = load()
    for argv, expected in ([[], False], [["--allow-download"], True]):
        try:
            module.main(["run", "--task", "q", "--sessions-dir", str(tmp_path), *argv])
        except SystemExit:
            pass
        assert made[-1]["allow_download"] is expected
