"""End to end on CPU: scripted personas chat with the real chat server over the fake backend."""

from fastapi.testclient import TestClient

from dllm_planners.agents.client import ServerClient
from dllm_planners.agents.load import load_metrics
from dllm_planners.agents.orchestrator import Orchestrator
from dllm_planners.agents.personas import Persona
from dllm_planners.agents.transcript import Transcript
from dllm_planners.api.app import create_app
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.serving.service import ChatService
from dllm_planners.serving.store import ServerStore
from dllm_planners.serving.worker import Worker
from tests.support.agent_fakes import MODEL_KEY, SETTINGS, make_server
from tests.support.scripted_chat import ScriptedChatModel
from tests.support.serving_fakes import FakeBackend


def personas(n, max_turns=2):
    return [
        Persona(
            id=f"p{i}",
            lang="es" if i % 2 else "en",
            topic="t",
            style="s",
            goal="g",
            max_turns=max_turns,
        )
        for i in range(n)
    ]


def orchestrate(http, tmp_path, ps):
    transcript = Transcript(tmp_path / "personas.jsonl")
    model = ScriptedChatModel(["¿Y entonces?"])
    result = Orchestrator(model, ServerClient(http), ps, SETTINGS, transcript=transcript).run()
    return result, transcript.events()


def test_two_rounds_then_all_ended(tmp_path):
    http, worker = make_server(tmp_path)
    try:
        result, events = orchestrate(http, tmp_path, personas(2))
    finally:
        worker.stop()
    assert result.stop_reason == "all_ended" and len(result.posted) == 4
    replies = [e for e in events if e["kind"] == "reply"]
    assert [r["record"]["status"] for r in replies] == ["ok"] * 4
    assert all(r["text"] for r in replies)
    out = load_metrics(events, wall_s=result.wall_s, info={"model_key": MODEL_KEY, "max_batch": 8})
    assert out["requests"]["answered"] == 4 and out["requests"]["missing"] == 0


def test_requests_of_a_round_share_a_batch(tmp_path):
    store = ServerStore(tmp_path / "chat")
    worker = Worker(FakeBackend(), store, window_s=0.5, max_batch=4)
    worker.start()
    app = create_app(
        tmp_path / "runs",
        tokenizer_loader=lambda hf_id, revision, trust: FakeTokenizer(),
        chat=ChatService(worker, store, MODEL_KEY),
    )
    try:
        _, events = orchestrate(TestClient(app), tmp_path, personas(2, max_turns=1))
    finally:
        worker.stop()
    batch_ids = {e["record"]["batch_id"] for e in events if e["kind"] == "reply"}
    assert len(batch_ids) == 1
