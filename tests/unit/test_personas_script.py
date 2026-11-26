import importlib.util
import json
from pathlib import Path

from tests.support.agent_fakes import make_server
from tests.support.scripted_chat import ScriptedChatModel

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "personas.py"


def load():
    spec = importlib.util.spec_from_file_location("personas_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def personas_file(tmp_path) -> Path:
    path = tmp_path / "p.yaml"
    path.write_text(
        "personas:\n"
        "  - {id: a, lang: es, topic: t, style: s, goal: g, max_turns: 2, opening: Hola}\n"
        "  - {id: b, lang: en, topic: t, style: s, goal: g, max_turns: 1}\n",
        encoding="utf-8",
    )
    return path


def test_defaults():
    parser = load().build_parser()
    args = parser.parse_args(["run"])
    assert args.personas.parts[-3:] == ("configs", "personas", "starter.yaml")
    assert args.base_url == "http://127.0.0.1:8000"
    assert args.persona_model == "qwen2.5-1.5b-instruct-ar"
    assert (args.max_rounds, args.max_turns_total, args.max_wall_s) == (10, 100, 3600.0)
    assert (args.max_persona_tokens, args.wait_timeout_s, args.think_time_s) == (50000, 1800.0, 0.0)
    assert (args.planner, args.tau, args.k, args.grouping) == (
        "threshold-prefix",
        0.9,
        None,
        "co-reveal",
    )
    assert (args.server_max_new_tokens, args.seed, args.allow_download) == (128, 0, False)
    assert args.sessions_dir.parts[-2:] == ("runs", "persona-sessions")
    assert parser.parse_args(["load", "x"]).session == Path("x")


def run_once(tmp_path):
    http, worker = make_server(tmp_path)
    try:
        return load().main(
            [
                "run",
                "--personas",
                str(personas_file(tmp_path)),
                "--sessions-dir",
                str(tmp_path / "s"),
            ],
            model=ScriptedChatModel(["¿Y?"]),
            http=http,
        )
    finally:
        worker.stop()


def test_run_writes_session(tmp_path):
    out = run_once(tmp_path)
    session = Path(out["session"])
    assert session.parent == tmp_path / "s"
    assert {p.name for p in session.iterdir()} == {"personas.jsonl", "run.json", "load.json"}
    assert out["stop_reason"] == "all_ended"
    load_json = json.loads((session / "load.json").read_text(encoding="utf-8"))
    assert load_json["requests"]["answered"] == 3
    run = json.loads((session / "run.json").read_text(encoding="utf-8"))
    assert run["stop_reason"] == "all_ended" and run["missing"] == []
    assert run["settings"] == {
        "planner": "threshold-prefix",
        "tau": 0.9,
        "grouping": "co-reveal",
        "max_new_tokens": 128,
    }
    assert [p["id"] for p in run["personas"]] == ["a", "b"]
    assert run["server"]["model_key"] and "git" in run


def test_load_recomputes_without_server(tmp_path):
    session = Path(run_once(tmp_path)["session"])
    before = (session / "load.json").read_bytes()
    (session / "load.json").unlink()
    load().main(["load", str(session)])
    assert (session / "load.json").read_bytes() == before


def test_model_is_never_downloaded_without_the_flag(monkeypatch, tmp_path):
    from dllm_planners.agents import hf_chat

    made = []

    class Spy:
        def __init__(self, key, **kwargs):
            made.append((key, kwargs))
            raise SystemExit(0)

    monkeypatch.setattr(hf_chat, "HFChatModel", Spy)
    module = load()
    for extra, expected in ([[], False], [["--allow-download"], True]):
        try:
            module.main(["run", "--sessions-dir", str(tmp_path), *extra])
        except SystemExit:
            pass
        assert made[-1][0] == "qwen2.5-1.5b-instruct-ar"
        assert made[-1][1]["allow_download"] is expected
