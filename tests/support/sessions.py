"""Real agent and persona sessions on disk for API tests, written by the phase 4 and 5 code paths
(scripted models, the chat server over the fake backend; no weights, no GPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

from dllm_planners.agents.client import ServerClient
from dllm_planners.agents.guards import Limits, always
from dllm_planners.agents.loop import AgentLoop
from dllm_planners.agents.tools import Budget, ToolBox
from dllm_planners.agents.transcript import Transcript
from dllm_planners.api.app import create_app
from tests.support.agent_fakes import SETTINGS, make_server
from tests.support.scripted_chat import ScriptedChatModel, call

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
EVAL_TASK = "cp4-pard-language-gap"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_agent_session(
    root: Path,
    tmp_path: Path,
    *,
    eval: bool = False,
    deny: bool = False,
    gated: bool = False,
    approved: bool = True,
    approve: str | None = None,
) -> str:
    """One agent session under `root`; returns its session id. `gated`: a plan, two generates
    (the second past a free quota of 1, so it hits the gate, answered with `approved`) and an
    answer. `approve` is the channel written in the start event (web, cli or yes-flag)."""
    if eval:
        http = TestClient(create_app(tmp_path / "api-runs"))
        model = ScriptedChatModel(
            [
                "Plan: read the results.\n" + call("read_results", {"experiment": "cp4-dllm-mgsm"}),
                "Yes: Spanish 1.76 vs English 2.25 (ptau0.9-b16), measured.\nANSWER: yes",
            ]
        )
        out = _script("agent").main(
            ["eval", "--only", EVAL_TASK, "--sessions-dir", str(root), "--yes"],
            model=model,
            http=http,
        )
        session = Path(out["sessions"][0])
        return f"{session.parent.name}/{session.name}"
    http, worker = make_server(tmp_path / "server")
    try:
        if deny or gated:
            # The real loop with the gate set to deny: a generate past a free quota of 0.
            session = root / "20990101T000000000000Z-adhoc"
            session.mkdir(parents=True)
            loop = AgentLoop(
                ScriptedChatModel(
                    [
                        "Plan: generate once.\n" + call("generate", {"prompt": "hola", **SETTINGS}),
                        call("generate", {"prompt": "chau", **SETTINGS}),
                        "Done.",
                    ]
                    if gated
                    else [
                        "Plan: generate once.\n" + call("generate", {"prompt": "hola", **SETTINGS}),
                        "I was not allowed to generate.",
                    ]
                ),
                ToolBox(ServerClient(http), Budget(), log_path=session / "calls.jsonl"),
                limits=Limits(free_generations=1 if gated else 0),
                approve=always(approved if gated else False),
                transcript=Transcript(session / "transcript.jsonl"),
                session_info={"approve": approve} if approve else None,
            )
            result = loop.run("Generate one answer.")
            (session / "answer.md").write_text(str(result.answer), encoding="utf-8")
            return session.name
        model = ScriptedChatModel(["Plan: list them.\n" + call("list_planners"), "Listed."])
        out = _script("agent").main(
            ["run", "--task", "Which planners?", "--sessions-dir", str(root), "--yes"],
            model=model,
            http=http,
        )
        return Path(out["sessions"][0]).name
    finally:
        worker.stop()


def make_persona_session(root: Path, tmp_path: Path) -> tuple[str, Path]:
    """One simulated-users session under `root`; returns (session id, chat store dir)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    personas = tmp_path / "personas.yaml"
    personas.write_text(
        "personas:\n"
        "  - {id: a, lang: es, topic: t, style: s, goal: g, max_turns: 2, opening: Hola}\n"
        "  - {id: b, lang: en, topic: t, style: s, goal: g, max_turns: 1}\n",
        encoding="utf-8",
    )
    http, worker = make_server(tmp_path / "server")
    try:
        out = _script("personas").main(
            ["run", "--personas", str(personas), "--sessions-dir", str(root)],
            model=ScriptedChatModel(["¿Y?"]),
            http=http,
        )
    finally:
        worker.stop()
    return Path(out["session"]).name, tmp_path / "server" / "chat"
