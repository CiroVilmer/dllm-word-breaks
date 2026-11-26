"""A running chat server for agent-tool tests: the phase 1 app over the fake backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from dllm_planners.api.app import create_app
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.serving.service import ChatService
from dllm_planners.serving.store import ServerStore
from dllm_planners.serving.worker import Worker
from tests.support.serving_fakes import FakeBackend

MODEL_KEY = "fast-dllm-v2-1.5b"
SETTINGS = {"planner": "threshold-prefix", "tau": 0.9, "max_new_tokens": 64, "seed": 0}


def make_server(tmp_path, backend=None, *, start=True):
    """(client, worker): the chat store under tmp_path/chat, the API runs dir tmp_path/runs (kept
    apart). The caller stops the worker."""
    store = ServerStore(tmp_path / "chat")
    worker = Worker(backend or FakeBackend(), store, window_s=0.0)
    if start:
        worker.start()
    app = create_app(
        tmp_path / "runs",
        tokenizer_loader=lambda hf_id, revision, trust: FakeTokenizer(),
        chat=ChatService(worker, store, MODEL_KEY),
    )
    return TestClient(app), worker
