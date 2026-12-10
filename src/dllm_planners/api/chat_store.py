"""Read-only reader of the chat server's store, served with no chat model and no GPU.

The chat server (`serving/`, ADR-0015 proposed) writes every conversation, request record and
generation under its chat dir (default `runs/chat`). These routes read that store directly, so
past conversations and the replies that agent and persona sessions link to stay readable when
`serve.py` runs without `--chat-model`. They never write."""

from __future__ import annotations

import json
import logging
import threading
from collections import Counter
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

logger = logging.getLogger(__name__)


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


class PlannerStat(BaseModel):
    """The stored replies of one planner on one model, scored as in the committed reports:
    tokens kept per reveal forward, and broken_words@2 per 100 words in the persona's language.
    Exploratory: simulated conversations, never paper data."""

    model_key: str
    planner_name: str
    planner_params: dict[str, Any]
    lang: str  # "es" or "en" (the persona's language), or "all" (the two, and manual chats)
    n_replies: int
    n_conversations: int  # the bootstrap unit: replies of one conversation are resampled together
    tokens_per_forward: float | None  # pooled: kept tokens / distinct reveal forwards
    tokens_per_forward_ci95: list[float | None]
    n_scored: int  # replies in a known language, the only ones with broken words
    broken_per_100: float | None  # pooled: 100 * broken words / words (broken_words@2)
    broken_per_100_ci95: list[float | None]
    cut_at_limit: float | None  # share of replies stopped by max_new_tokens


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


# (run id, lang) -> (planner key, counters). A run never changes once written, so it is scored
# once per process: broken_words@2 takes 10-25 ms a reply with the lexicon loaded.
_SCORES: dict[tuple[str, str | None], tuple[tuple[str, str, str], dict[str, float]]] = {}
_SCORES_LOCK = threading.Lock()


def _scored_run(
    store: ServerStore, run_id: str, lang: str | None
) -> tuple[tuple[str, str, str], dict[str, float]] | None:
    """(model, planner name, params json) and the reply's counters; broken words only with a
    language. None for a run that does not read."""
    from dllm_planners.analysis.items import broken_words_by_sample
    from dllm_planners.metrics.broken_words_v2 import get_lexicon, score_sample

    cached = _SCORES.get((run_id, lang))
    if cached is not None:
        return cached
    try:
        check_run_id(run_id)
        run_dir = store.runs_dir / run_id
        manifest = json.loads((run_dir / "manifest.json").read_text())
        (sample_dir,) = [d for d in (run_dir / "samples").iterdir() if d.is_dir()]
        result = json.loads((sample_dir / "result.json").read_text())
        planner = manifest["planner"]
        key = (
            manifest["model"]["key"],
            planner["name"],
            json.dumps(planner["count"]["params"], sort_keys=True),
        )
        kept = [t for t in result["tokens"] if t.get("reveal_fwd") is not None]
        counts = {
            "replies": 1.0,
            "cut": float(result["stopped_by"] == "length"),
            "scored": 0.0,
            "broken": 0.0,
            "words": 0.0,
        }
        if lang is not None:
            rows = score_sample(result, manifest, lang=lang, lexicon=_lexicon(get_lexicon))
            sample = rows[0]
            bw = broken_words_by_sample(rows)[sample["sample_id"]]
            counts.update(scored=1.0, broken=float(bw["bw_broken"]), words=float(bw["bw_words"]))
            counts.update(kept=float(sample["n_kept"]), fwds=float(sample["n_kept_fwds"]))
        else:
            counts.update(kept=float(len(kept)), fwds=float(len({t["reveal_fwd"] for t in kept})))
    except (OSError, ValueError, KeyError, TypeError, InvalidRequest):
        return None
    _SCORES[(run_id, lang)] = (key, counts)
    return _SCORES[(run_id, lang)]


_LEXICON: list[Any] = []


def _lexicon(load: Any) -> Any:
    with _SCORES_LOCK:
        if not _LEXICON:
            _LEXICON.append(load())
        return _LEXICON[0]


def _lang(origin: ConversationOrigin | None) -> str | None:
    """A persona's language, from its id ("es-cocina"); None for manual chats and agents."""
    if origin is None or origin.kind != "persona":
        return None
    prefix = origin.label.split("-", 1)[0]
    return prefix if prefix in ("es", "en") else None


def _ratio(num: float, den: float, scale: float = 1.0) -> float | None:
    return scale * num / den if den > 0 else None


STATS = (
    lambda t: _ratio(t["kept"], t["fwds"]),
    lambda t: _ratio(t["broken"], t["words"], 100.0),
)


def planner_stats(
    store: ServerStore, origins: dict[str, ConversationOrigin] | None = None
) -> list[PlannerStat]:
    """Every reply of the store, grouped by model and planner (from its run's manifest), overall
    and per persona language. Rates are pooled sum/sum, as in the committed reports; 95% CIs by
    percentile bootstrap over conversations. Replies without a readable run are left out."""
    from dllm_planners.analysis.aggregate import bootstrap_replicates, percentile_ci

    origins = origins or {}
    directory = store.conversations_dir
    if not directory.is_dir():
        return []
    records, _ = _records(store)
    # (planner key, lang) -> conversation id -> summed counters
    groups: dict[tuple[tuple[str, str, str], str], dict[str, Counter]] = {}
    for path in sorted(directory.glob("*.jsonl")):
        turns, _ = _turns(store, path.stem)
        lang = _lang(origins.get(path.stem))
        for turn in turns:
            record = (
                records.get(turn.get("request_id")) if turn.get("role") == "assistant" else None
            )
            run_id = record.get("run_id") if record else None
            scored = _scored_run(store, run_id, lang) if isinstance(run_id, str) else None
            if scored is None:
                continue
            key, counts = scored
            for bucket in ("all", lang) if lang else ("all",):
                units = groups.setdefault((key, bucket), {})
                units.setdefault(path.stem, Counter()).update(counts)
    out = []
    for seed, ((key, lang), units) in enumerate(sorted(groups.items())):
        total: Counter = sum(units.values(), Counter())
        reps = bootstrap_replicates(units, list(STATS), seed=seed)
        tpf, bw = (percentile_ci(r) for r in reps)
        model_key, name, params = key
        out.append(
            PlannerStat(
                model_key=model_key,
                planner_name=name,
                planner_params=json.loads(params),
                lang=lang,
                n_replies=int(total["replies"]),
                n_conversations=len(units),
                tokens_per_forward=STATS[0](total),
                tokens_per_forward_ci95=list(tpf),
                n_scored=int(total["scored"]),
                broken_per_100=STATS[1](total),
                broken_per_100_ci95=list(bw),
                cut_at_limit=_ratio(total["cut"], total["replies"]),
            )
        )
    return out


def warm_planner_stats(store: ServerStore, origins: Any) -> None:
    """Score the store once in the background, so the first page that asks does not wait."""

    def run() -> None:
        try:
            planner_stats(store, origins())
        except Exception:  # a warm-up never takes the API down; the request path raises instead
            logger.exception("planner stats warm-up failed")

    threading.Thread(target=run, name="planner-stats-warmup", daemon=True).start()


def build_chat_store_router(
    chat_dir: Path,
    tokenizers: TokenizerCache,
    agent_root: Path | None = None,
    persona_root: Path | None = None,
    *,
    warm: bool = False,
) -> APIRouter:
    router = APIRouter(prefix="/api/chat-store")
    store = ServerStore(Path(chat_dir))  # construction writes nothing; only reads are called

    def origins() -> dict[str, ConversationOrigin]:
        return conversation_origins(agent_root, persona_root)

    if warm:
        warm_planner_stats(store, origins)

    @router.get("/conversations", response_model=list[ConversationSummary])
    def conversations() -> list[ConversationSummary]:
        return list_conversations(store, origins())

    @router.get("/planner-stats", response_model=list[PlannerStat])
    def get_planner_stats() -> list[PlannerStat]:
        """Per model and planner: tokens kept per forward and broken words per 100 words
        (broken_words@2) of the stored replies, overall and per persona language, with 95%
        bootstrap CIs over conversations. Exploratory: simulated users, never paper data."""
        return planner_stats(store, origins())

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
