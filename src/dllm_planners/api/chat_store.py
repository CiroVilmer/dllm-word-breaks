"""Read-only reader of the chat server's store, served with no chat model and no GPU.

The chat server (`serving/`, ADR-0015 proposed) writes every conversation, request record and
generation under its chat dir (default `runs/chat`). These routes read that store directly, so
past conversations and the replies that agent and persona sessions link to stay readable when
`serve.py` runs without `--chat-model`. They never write."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from dllm_planners.api.errors import Conflict, InvalidRequest, NotFound
from dllm_planners.api.jsonl import read_jsonl
from dllm_planners.api.models import SampleBundle
from dllm_planners.api.paths import check_run_id
from dllm_planners.api.routes import BAD_REQUEST, CONFLICT, NOT_FOUND, _errors
from dllm_planners.api.service import load_manifest, load_sample
from dllm_planners.api.sessions import ConversationOrigin, conversation_origins
from dllm_planners.api.tokenizers import TokenizerCache
from dllm_planners.serving.store import ServerStore


class ConversationSummary(BaseModel):
    conversation_id: str
    n_turns: int
    last_content: str | None
    title: str  # a readable name: its origin and its first user message
    origin: ConversationOrigin | None  # the persona or agent session that wrote it, if any
    updated: float  # mtime of the conversation file, seconds since the epoch
    # The planner of its first reply's run, as in the run's manifest ("<count rule> x <grouping
    # rule>" and the count rule's params); None when no reply has a readable run.
    planner_name: str | None = None
    planner_params: dict[str, Any] = {}


class ChatTurn(BaseModel):
    role: str
    content: str
    request_id: str | None
    status: str | None  # of the turn's request record; None while pending or without one
    error: str | None


class ConversationDetail(BaseModel):
    conversation_id: str
    title: str
    origin: ConversationOrigin | None
    turns: list[ChatTurn]
    corrupt_lines: int  # unreadable lines skipped in the conversation file and records.jsonl


# The store's own readers parse every line unguarded; these skip a truncated line instead (a server
# killed mid-write), and read without the worker's lock, so a line being written may be partial.


def _turns(store: ServerStore, conversation_id: str) -> tuple[list[dict], int]:
    rows, corrupt = read_jsonl(store.conversations_dir / f"{conversation_id}.jsonl")
    turns = [
        r for r in rows if isinstance(r.get("role"), str) and isinstance(r.get("content"), str)
    ]
    return turns, corrupt + len(rows) - len(turns)


def _records(store: ServerStore) -> tuple[dict[str, dict], int]:
    """request id -> its record (the last line of an id wins, as in `ServerStore.record`)."""
    if not store.records_path.is_file():
        return {}, 0
    rows, corrupt = read_jsonl(store.records_path)
    records = {r["request_id"]: r for r in rows if isinstance(r.get("request_id"), str)}
    return records, corrupt


TITLE_CHARS = 80


def title_for(turns: list[dict], origin: ConversationOrigin | None) -> str:
    """The conversation's name: who wrote it (persona or agent) and its first user message."""
    first = next((t["content"] for t in turns if t.get("role") == "user"), None)
    if first is None:
        return "Conversación vacía"
    first = " ".join(first.split())
    prefix = ""
    if origin is not None:
        prefix = f"Persona {origin.label}: " if origin.kind == "persona" else "Agente: "
    title = prefix + first
    return title if len(title) <= TITLE_CHARS else title[: TITLE_CHARS - 1].rstrip() + "…"


def _planner(
    store: ServerStore, turns: list[dict], records: dict[str, dict]
) -> tuple[str | None, dict[str, Any]]:
    """The planner of the first reply that has a run whose manifest reads."""
    for turn in turns:
        record = records.get(turn.get("request_id")) if turn.get("role") == "assistant" else None
        run_id = record.get("run_id") if record else None
        if not isinstance(run_id, str):
            continue
        try:
            check_run_id(run_id)
            planner = json.loads((store.runs_dir / run_id / "manifest.json").read_text())["planner"]
            return planner["name"], dict(planner["count"]["params"])
        except (OSError, ValueError, KeyError, TypeError, InvalidRequest):
            continue
    return None, {}


def list_conversations(
    store: ServerStore, origins: dict[str, ConversationOrigin] | None = None
) -> list[ConversationSummary]:
    origins = origins or {}
    directory = store.conversations_dir
    if not directory.is_dir():
        return []
    records, _ = _records(store)
    out = []
    for path in directory.glob("*.jsonl"):
        turns, _ = _turns(store, path.stem)
        origin = origins.get(path.stem)
        planner_name, planner_params = _planner(store, turns, records)
        out.append(
            ConversationSummary(
                conversation_id=path.stem,
                title=title_for(turns, origin),
                origin=origin,
                n_turns=len(turns),
                last_content=turns[-1].get("content") if turns else None,
                updated=path.stat().st_mtime,
                planner_name=planner_name,
                planner_params=planner_params,
            )
        )
    out.sort(key=lambda c: c.updated, reverse=True)
    return out


def conversation(
    store: ServerStore,
    conversation_id: str,
    origins: dict[str, ConversationOrigin] | None = None,
) -> ConversationDetail:
    check_run_id(conversation_id)
    if not store.has_conversation(conversation_id):
        raise NotFound(f"conversation {conversation_id!r} not found")
    rows, corrupt = _turns(store, conversation_id)
    records, corrupt_records = _records(store)
    turns = []
    for turn in rows:
        rid = turn.get("request_id")
        record = records.get(rid) if isinstance(rid, str) else None
        turns.append(
            ChatTurn(
                role=turn["role"],
                content=turn["content"],
                request_id=rid if isinstance(rid, str) else None,
                status=record.get("status") if record else None,
                error=record.get("error") if record else None,
            )
        )
    origin = (origins or {}).get(conversation_id)
    return ConversationDetail(
        conversation_id=conversation_id,
        title=title_for(rows, origin),
        origin=origin,
        turns=turns,
        corrupt_lines=corrupt + corrupt_records,
    )


def bundle(store: ServerStore, request_id: str, tokenizers: TokenizerCache) -> SampleBundle:
    check_run_id(request_id)
    record = _records(store)[0].get(request_id)
    if record is None:
        raise NotFound(f"request {request_id!r} is not in the local chat store")
    run_id = record.get("run_id")
    if record.get("status") != "ok" or not isinstance(run_id, str):
        raise Conflict(record.get("error") or f"request {request_id!r} has no run")
    check_run_id(run_id)
    run_dir = store.runs_dir / run_id
    return load_sample(run_dir, request_id, load_manifest(run_dir), tokenizers)


def build_chat_store_router(
    chat_dir: Path,
    tokenizers: TokenizerCache,
    agent_root: Path | None = None,
    persona_root: Path | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/chat-store")
    store = ServerStore(Path(chat_dir))  # construction writes nothing; only reads are called

    def origins() -> dict[str, ConversationOrigin]:
        return conversation_origins(agent_root, persona_root)

    @router.get("/conversations", response_model=list[ConversationSummary])
    def conversations() -> list[ConversationSummary]:
        return list_conversations(store, origins())

    @router.get(
        "/conversations/{conversation_id}",
        response_model=ConversationDetail,
        responses=_errors(BAD_REQUEST, NOT_FOUND),
    )
    def get_conversation(conversation_id: str) -> ConversationDetail:
        return conversation(store, conversation_id, origins())

    @router.get(
        "/requests/{request_id}/bundle",
        response_model=SampleBundle,
        responses=_errors(BAD_REQUEST, NOT_FOUND, CONFLICT),
    )
    def get_bundle(request_id: str) -> SampleBundle:
        return bundle(store, request_id, tokenizers)

    return router
