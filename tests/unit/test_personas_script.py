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


def test_swap_models_records_swaps_and_releases_the_server(tmp_path):
    http, worker = make_server(tmp_path)
    try:
        out = load().main(
            [
                "run",
                "--personas",
                str(personas_file(tmp_path)),
                "--sessions-dir",
                str(tmp_path / "s"),
                "--swap-models",
            ],
            model=ScriptedChatModel(["¿Y?"]),
            http=http,
        )
    finally:
        worker.stop()
    session = Path(out["session"])
    events = [json.loads(line) for line in (session / "personas.jsonl").read_text().splitlines()]
    steps = [e["step"] for e in events if e["kind"] == "swap"]
    assert steps[0] == "server_release" and "server_load" in steps
    assert worker.backend.loaded is False  # the run ends with the server's model released
    assert worker.backend.held is False  # and without hold: the next web chat reloads it
    run = json.loads((session / "run.json").read_text(encoding="utf-8"))
    assert run["swap_models"] is True


def test_cpu_device_defaults_to_bf16(monkeypatch, tmp_path):
    from dllm_planners.agents import hf_chat

    made = []

    class Spy:
        def __init__(self, key, **kwargs):
            made.append(kwargs)
            raise SystemExit(0)

    monkeypatch.setattr(hf_chat, "HFChatModel", Spy)
    try:
        load().main(["run", "--sessions-dir", str(tmp_path), "--device", "cpu"])
    except SystemExit:
        pass
    assert made[-1]["dtype"] == "bf16"


def test_failures_flags_every_reply_from_the_chat_store(tmp_path, capsys):
    from dllm_planners.agents.failures import Scorers

    session = Path(run_once(tmp_path)["session"])
    scorers = Scorers(
        text=lambda result, manifest: "dos dos palabras",
        broken=lambda result, manifest, lang: [
            {
                "kind": "word",
                "word": "dos",
                "context": "dos dos",
                "subtype": "duplicate",
                "broken": True,
            }
        ],
        language=lambda result, manifest, lang: {"response_pass": True},
    )
    out = load().main(
        ["failures", str(session), "--chat-dir", str(tmp_path / "chat")], scorers=scorers
    )
    failures = json.loads((session / "failures.json").read_text(encoding="utf-8"))
    assert failures["counts"]["replies"] == 3 and failures["counts"]["scored"] == 3
    assert failures["counts"]["by_kind"]["broken_word"] == 3
    assert out[str(session)]["flagged"] == 3
    assert "3 of 3 replies flagged" in capsys.readouterr().out


def test_planners_rotate_over_personas(tmp_path):
    path = tmp_path / "planners.yaml"
    path.write_text(
        "planners:\n"
        "  - {planner: topk, k: 1}\n"
        "  - {planner: topk, k: 8, grouping: one-per-word}\n"
        "  - {planner: threshold-prefix, tau: 0.9}\n",
        encoding="utf-8",
    )
    own = load().persona_planners(path, ["a", "b", "c", "d"], offset=1)
    assert [own[p].get("k") for p in "abcd"] == [8, None, 1, 8]
    assert own["a"]["grouping"] == "one-per-word" and own["b"]["grouping"] == "co-reveal"


def test_run_with_planners_posts_each_personas_own(tmp_path):
    planners = tmp_path / "planners.yaml"
    planners.write_text(
        "planners:\n  - {planner: topk, k: 2}\n  - {planner: threshold-prefix, tau: 1.0}\n",
        encoding="utf-8",
    )
    from tests.support.serving_fakes import FakeBackend

    backend = FakeBackend()
    http, worker = make_server(tmp_path, backend)
    try:
        load().main(
            [
                "run",
                "--personas",
                str(personas_file(tmp_path)),
                "--sessions-dir",
                str(tmp_path / "s"),
                "--planners",
                str(planners),
            ],
            model=ScriptedChatModel(["¿Y?"]),
            http=http,
        )
    finally:
        worker.stop()
    (session,) = (tmp_path / "s").iterdir()
    run = json.loads((session / "run.json").read_text())
    assert run["persona_settings"]["a"]["planner"] == "topk"
    assert run["persona_settings"]["b"] == {
        "planner": "threshold-prefix",
        "tau": 1.0,
        "grouping": "co-reveal",
    }
    planners_used = {r.settings.planner for r in backend.requests.values()}
    assert planners_used == {"topk", "threshold-prefix"}
