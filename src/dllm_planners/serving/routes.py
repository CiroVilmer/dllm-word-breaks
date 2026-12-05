"""Chat routes under /api/chat (ADR-0015, proposed). Included by `api.app.create_app` only when it
is given a `ChatService`."""

from __future__ import annotations

import dataclasses

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from dllm_planners.api.errors import Conflict, NotFound
from dllm_planners.api.models import SampleBundle
from dllm_planners.api.paths import check_run_id
from dllm_planners.api.service import load_manifest, load_sample
from dllm_planners.api.tokenizers import TokenizerCache
from dllm_planners.runs.config import CO_REVEAL, GROUPINGS, PLANNERS
from dllm_planners.serving.approvals import MAX_TIMEOUT_S
from dllm_planners.serving.service import ChatService
from dllm_planners.serving.types import DecodeSettings, PlannerName


class SettingsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    planner: PlannerName
    tau: float | None = None
    k: int | None = None
    grouping: str = CO_REVEAL
    max_new_tokens: int = 128
    seed: int = 0


# Response models: typing only, for the OpenAPI document and the web's generated types. The
# routes return the same JSON as before.
class ChatInfo(BaseModel):
    model_key: str
    max_batch: int
    stub: bool = False  # True under `serve.py --chat-stub`: noise text, never data
    loaded: bool | None = None  # whether the model is in memory now (None: unknown)


class ModelControlBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    settings: SettingsBody


class ModelControlOut(BaseModel):
    action: str  # load | release
    seconds: float
    loaded: bool | None


class PlannersOut(BaseModel):
    planners: list[str]
    groupings: list[str]


class NewConversation(BaseModel):
    conversation_id: str


class TurnAccepted(BaseModel):
    request_id: str


class ConversationTurns(BaseModel):
    conversation_id: str
    turns: list[dict]


class ServerRecordOut(BaseModel):
    """`serving.store.ServerRecord` as JSON (a 202 `{"status": "pending"}` while it runs)."""

    request_id: str
    conversation_id: str
    turn: int
    status: str
    run_id: str | None
    batch_id: str
    batch_peers: list[str]
    submitted_at: float
    started_at: float
    finished_at: float
    error: str | None = None


class TurnBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str
    settings: SettingsBody
    isolated: bool = False


class ApprovalBody(BaseModel):
    """An agent asks a person to approve one costly call (`agents/guards.py` `web_approval`)."""

    model_config = ConfigDict(extra="forbid")

    session: str = Field(max_length=200)
    tool: str = Field(max_length=100)
    arguments: dict
    number: int = Field(ge=1)
    timeout_s: float = Field(gt=0, le=MAX_TIMEOUT_S)


class DecisionBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    approved: bool


class ApprovalOut(BaseModel):
    id: str
    session: str
    tool: str
    arguments: dict
    number: int
    status: str  # pending | approved | rejected | expired
    created_at: float
    expires_at: float
    decided_at: float | None


def build_chat_router(service: ChatService, tokenizers: TokenizerCache) -> APIRouter:
    router = APIRouter(prefix="/api/chat")

    @router.post("/conversations", response_model=NewConversation)
    def new_conversation() -> dict:
        return {"conversation_id": service.new_conversation()}

    @router.get("/conversations/{conversation_id}", response_model=ConversationTurns)
    def get_conversation(conversation_id: str) -> dict:
        check_run_id(conversation_id)
        return {"conversation_id": conversation_id, "turns": service.turns(conversation_id)}

    @router.post(
        "/conversations/{conversation_id}/turns", status_code=202, response_model=TurnAccepted
    )
    def post_turn(conversation_id: str, body: TurnBody) -> dict:
        check_run_id(conversation_id)
        settings = DecodeSettings(**body.settings.model_dump())
        rid = service.post_turn(conversation_id, body.content, settings, body.isolated)
        return {"request_id": rid}

    @router.get("/requests/{request_id}", response_model=ServerRecordOut)
    def get_request(request_id: str):
        check_run_id(request_id)
        if service.worker.is_pending(request_id):
            return JSONResponse(status_code=202, content={"status": "pending"})
        record = service.store.record(request_id)
        if record is None:
            raise NotFound(f"request {request_id!r} not found")
        return dataclasses.asdict(record)

    @router.get("/requests/{request_id}/events")
    def request_events(request_id: str) -> StreamingResponse:
        check_run_id(request_id)
        if not service.known(request_id):
            raise NotFound(f"request {request_id!r} not found")
        return StreamingResponse(service.events(request_id), media_type="text/event-stream")

    @router.get("/requests/{request_id}/bundle", response_model=SampleBundle)
    def request_bundle(request_id: str):
        """The read-only API's sample bundle of a finished request (chat runs live under the
        chat store, not the API's runs dir, so bench hour estimates never pool them)."""
        check_run_id(request_id)
        if service.worker.is_pending(request_id):
            return JSONResponse(status_code=202, content={"status": "pending"})
        record = service.store.record(request_id)
        if record is None:
            raise NotFound(f"request {request_id!r} not found")
        if record.status != "ok" or record.run_id is None:
            raise Conflict(record.error or f"request {request_id!r} has no run")
        run_dir = service.store.runs_dir / record.run_id
        return load_sample(run_dir, request_id, load_manifest(run_dir), tokenizers)

    @router.post("/approvals", status_code=201, response_model=ApprovalOut)
    def create_approval(body: ApprovalBody) -> dict:
        return service.approvals.create(**body.model_dump())

    @router.get("/approvals", response_model=list[ApprovalOut])
    def list_approvals(status: str | None = None) -> list[dict]:
        return service.approvals.list(status=status)

    @router.get("/approvals/{approval_id}", response_model=ApprovalOut)
    def get_approval(approval_id: str) -> dict:
        check_run_id(approval_id)
        return service.approvals.get(approval_id)

    @router.post("/approvals/{approval_id}/decision", response_model=ApprovalOut)
    def decide_approval(approval_id: str, body: DecisionBody) -> dict:
        check_run_id(approval_id)
        return service.approvals.decide(approval_id, approved=body.approved)

    @router.get("/info", response_model=ChatInfo)
    def info() -> dict:
        return {
            "model_key": service.model_key,
            "max_batch": service.worker.max_batch,
            "stub": service.stub,
            "loaded": service.loaded,
        }

    @router.post("/model/load", response_model=ModelControlOut)
    def model_load(body: ModelControlBody) -> dict:
        seconds = service.load_model(DecodeSettings(**body.settings.model_dump()))
        return {"action": "load", "seconds": seconds, "loaded": service.loaded}

    @router.post("/model/release", response_model=ModelControlOut)
    def model_release(hold: bool = True) -> dict:
        """`hold=false`: the next request reloads the model (the end of a persona run)."""
        seconds = service.release_model(hold=hold)
        return {"action": "release", "seconds": seconds, "loaded": service.loaded}

    @router.get("/planners", response_model=PlannersOut)
    def planners() -> dict:
        return {"planners": list(PLANNERS), "groupings": list(GROUPINGS)}

    return router
