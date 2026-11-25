"""What the chat routes call: conversations, turns and the replay of a request's generation."""

from __future__ import annotations

import threading
from collections.abc import Iterator

from dllm_planners.api.errors import ApiError, Conflict, NotFound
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


class ChatService:
    def __init__(self, worker: Worker, store: ServerStore, model_key: str) -> None:
        self.worker = worker
        self.store = store
        self.model_key = model_key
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
            history = self.store.conversation(conversation_id)
            self.store.append_turn(conversation_id, "user", content, None)
            messages = tuple({"role": t["role"], "content": t["content"]} for t in history)
            request = GenerationRequest(
                request_id=new_request_id(),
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

    def known(self, request_id: str) -> bool:
        return self.worker.is_pending(request_id) or self.store.record(request_id) is not None

    def events(self, request_id: str) -> Iterator[str]:
        """SSE frames: wait for the generation, then replay it (or one error frame)."""
        record = self.worker.wait(request_id)
        if record is None:
            yield format_sse(error_event(f"request {request_id} has no record"))
            return
        if record.status != "ok":
            yield format_sse(error_event(record.error or "generation failed"))
            return
        steps, result = self.store.steps_and_result(record)
        for event in reveal_events(steps, result):
            yield format_sse(event)
