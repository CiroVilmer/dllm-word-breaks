"""What the chat routes call: conversations, turns and the replay of a request's generation."""

from __future__ import annotations

import threading
from collections.abc import Iterator

from dllm_planners.api.errors import ApiError, Conflict, NotFound
from dllm_planners.serving.approvals import ApprovalQueue
from dllm_planners.serving.events import error_event, format_sse, reveal_events
from dllm_planners.serving.store import ServerStore
from dllm_planners.serving.types import (
    DecodeSettings,
    GenerationRequest,
    new_request_id,
    validate_settings,
)
from dllm_planners.serving.worker import Worker


class TurnPending(Conflict):
    """The conversation's previous turn has not finished: turns of one conversation never race."""


class InvalidSettings(ApiError):
    status_code = 422

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def answered_turns(turns: list[dict]) -> list[dict]:
    """The turns a new prompt is built from: each user turn with its assistant reply. A user turn
    whose generation failed or was lost has no reply and is left out, so the prompt never holds
    two user turns in a row that the model never answered."""
    replied = {t["request_id"] for t in turns if t["role"] == "assistant"}
    return [t for t in turns if t["role"] == "assistant" or t["request_id"] in replied]


class ChatService:
    def __init__(
        self,
        worker: Worker,
        store: ServerStore,
        model_key: str,
        *,
        keepalive_s: float = 15.0,
        stub: bool = False,
    ) -> None:
        self.stub = stub  # `serve.py --chat-stub`: no model, noise text (`serving/stub.py`)
        self.approvals = ApprovalQueue(store.root / "approvals.jsonl")
        self.worker = worker
        self.store = store
        self.model_key = model_key
        self.keepalive_s = keepalive_s
        self._lock = threading.Lock()
        self._last: dict[str, str] = {}  # conversation id -> its latest request id

    def new_conversation(self) -> str:
        cid = new_request_id()
        self.store.create_conversation(cid)
        return cid

    def turns(self, conversation_id: str) -> list[dict]:
        if not self.store.has_conversation(conversation_id):
            raise NotFound(f"conversation {conversation_id!r} not found")
        return self.store.conversation(conversation_id)

    def post_turn(
        self, conversation_id: str, content: str, settings: DecodeSettings, isolated: bool
    ) -> str:
        """Append the user turn and queue the generation of the reply. Checks run first, so a
        rejected turn leaves the conversation and the queue untouched."""
        if not self.store.has_conversation(conversation_id):
            raise NotFound(f"conversation {conversation_id!r} not found")
        problems = validate_settings(self.model_key, settings)
        if problems:
            raise InvalidSettings(problems)
        with self._lock:
            last = self._last.get(conversation_id)
            if last is not None and self.worker.is_pending(last):
                raise TurnPending(f"turn {last} of {conversation_id!r} has not finished")
            history = answered_turns(self.store.conversation(conversation_id))
            rid = new_request_id()
            self.store.append_turn(conversation_id, "user", content, rid)
            messages = tuple({"role": t["role"], "content": t["content"]} for t in history)
            request = GenerationRequest(
                request_id=rid,
                conversation_id=conversation_id,
                turn=sum(t["role"] == "user" for t in history),
                messages=(*messages, {"role": "user", "content": content}),
                settings=settings,
                isolated=isolated,
                submitted_at=self.worker.clock(),
            )
            self.worker.submit(request)
            self._last[conversation_id] = request.request_id
        return request.request_id

    @property
    def loaded(self) -> bool | None:
        """Whether the backend holds its model (None if it cannot say)."""
        return getattr(self.worker.backend, "loaded", None)

    def load_model(self, settings: DecodeSettings, timeout_s: float = 1800) -> float:
        """Load the model now, on the worker thread; its seconds. The persona runner calls it
        before posting a round, so no request's record includes the load (design 2026-12-04)."""
        problems = validate_settings(self.model_key, settings)
        if problems:
            raise InvalidSettings(problems)
        return self.worker.control(lambda: self.worker.backend.load(settings), timeout_s)

    def release_model(self, timeout_s: float = 600, *, hold: bool = True) -> float:
        """Drop the model and free its GPU memory, after the running job; its seconds. With
        `hold` (a persona run lends the GPU to its model), jobs fail instead of reloading it until
        the next `load_model`, so a web chat cannot cause an out-of-memory error meanwhile."""
        return self.worker.control(lambda: self.worker.backend.release(hold=hold), timeout_s)

    def known(self, request_id: str) -> bool:
        return self.worker.is_pending(request_id) or self.store.record(request_id) is not None

    def events(self, request_id: str) -> Iterator[str]:
        """SSE frames: keepalive comments while the request waits, then the replay or one error
        frame. The keepalives let a closed client free this thread within `keepalive_s` and keep
        proxies from closing an idle stream."""
        while self.worker.is_pending(request_id) and not self.worker.stopped:
            self.worker.wait(request_id, timeout=self.keepalive_s)
            if self.worker.is_pending(request_id) and not self.worker.stopped:
                yield ": keepalive\n\n"
        record = self.store.record(request_id)
        if record is None:
            yield format_sse(error_event(f"request {request_id} has no record"))
            return
        if record.status != "ok":
            yield format_sse(error_event(record.error or "generation failed"))
            return
        steps, result = self.store.steps_and_result(record)
        for event in reveal_events(steps, result):
            yield format_sse(event)
