"""Read-only reader of the chat server's store, served with no chat model and no GPU.

The chat server (`serving/`, ADR-0015 proposed) writes every conversation, request record and
generation under its chat dir (default `runs/chat`). These routes read that store directly, so
past conversations and the replies that agent and persona sessions link to stay readable when
`serve.py` runs without `--chat-model`. They never write."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

from dllm_planners.api.errors import Conflict, NotFound
from dllm_planners.api.models import SampleBundle
from dllm_planners.api.paths import check_run_id
from dllm_planners.api.routes import BAD_REQUEST, CONFLICT, NOT_FOUND, _errors
from dllm_planners.api.service import load_manifest, load_sample
from dllm_planners.api.tokenizers import TokenizerCache
from dllm_planners.serving.store import ServerStore


class ConversationSummary(BaseModel):
    conversation_id: str
    n_turns: int
    last_content: str | None
    updated: float  # mtime of the conversation file, seconds since the epoch


class ChatTurn(BaseModel):
    role: str
    content: str
    request_id: str | None
    status: str | None  # of the turn's request record; None while pending or without one
    error: str | None


class ConversationDetail(BaseModel):
    conversation_id: str
    turns: list[ChatTurn]


def list_conversations(store: ServerStore) -> list[ConversationSummary]:
    directory = store.conversations_dir
    if not directory.is_dir():
        return []
    out = []
    for path in directory.glob("*.jsonl"):
        turns = store.conversation(path.stem)
        out.append(
            ConversationSummary(
                conversation_id=path.stem,
                n_turns=len(turns),
                last_content=turns[-1].get("content") if turns else None,
                updated=path.stat().st_mtime,
            )
        )
    out.sort(key=lambda c: c.updated, reverse=True)
    return out


def conversation(store: ServerStore, conversation_id: str) -> ConversationDetail:
    check_run_id(conversation_id)
    if not store.has_conversation(conversation_id):
        raise NotFound(f"conversation {conversation_id!r} not found")
    turns = []
    for turn in store.conversation(conversation_id):
        rid = turn.get("request_id")
        record = store.record(rid) if rid else None
        turns.append(
            ChatTurn(
                role=turn["role"],
                content=turn["content"],
                request_id=rid,
                status=record.status if record else None,
                error=record.error if record else None,
            )
        )
    return ConversationDetail(conversation_id=conversation_id, turns=turns)


def bundle(store: ServerStore, request_id: str, tokenizers: TokenizerCache) -> SampleBundle:
    check_run_id(request_id)
    record = store.record(request_id)
    if record is None:
        raise NotFound(f"request {request_id!r} is not in the local chat store")
    if record.status != "ok" or record.run_id is None:
        raise Conflict(record.error or f"request {request_id!r} has no run")
    run_dir = store.runs_dir / record.run_id
    return load_sample(run_dir, request_id, load_manifest(run_dir), tokenizers)


def build_chat_store_router(chat_dir: Path, tokenizers: TokenizerCache) -> APIRouter:
    router = APIRouter(prefix="/api/chat-store")
    store = ServerStore(Path(chat_dir))  # construction writes nothing; only reads are called

    @router.get("/conversations", response_model=list[ConversationSummary])
    def conversations() -> list[ConversationSummary]:
        return list_conversations(store)

    @router.get(
        "/conversations/{conversation_id}",
        response_model=ConversationDetail,
        responses=_errors(BAD_REQUEST, NOT_FOUND),
    )
    def get_conversation(conversation_id: str) -> ConversationDetail:
        return conversation(store, conversation_id)

    @router.get(
        "/requests/{request_id}/bundle",
        response_model=SampleBundle,
        responses=_errors(BAD_REQUEST, NOT_FOUND, CONFLICT),
    )
    def get_bundle(request_id: str) -> SampleBundle:
        return bundle(store, request_id, tokenizers)

    return router
