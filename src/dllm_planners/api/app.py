"""FastAPI app of the trace viewer (ADR-0012): read-only, local (127.0.0.1), over runs/, and
(ADR-0013) results/, configs/experiments/ and datasets/. The studies routes (Benchmarks overview)
also read reports/ (PDFs) and vault/30-experiments/ (note frontmatter), read-only.

`create_app` has no side effects: it reads nothing and loads no model or tokenizer, so the OpenAPI
export and the tests can call it freely. The chat routes (ADR-0015, proposed) are included only
when a ready `ChatService` is passed."""

import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from dllm_planners.api.bench import BenchRoots
from dllm_planners.api.chat_store import build_chat_store_router
from dllm_planners.api.errors import ApiError, CorruptRun
from dllm_planners.api.models import API_VERSION
from dllm_planners.api.routes import build_router
from dllm_planners.api.session_routes import build_session_router
from dllm_planners.api.studies import StudyRoots, build_studies_router
from dllm_planners.api.tokenizers import TokenizerCache, TokenizerLoader, load_registry_tokenizer
from dllm_planners.api.walkthrough import build_walkthrough_router
from dllm_planners.models.registry import REGISTRY_PATH
from dllm_planners.serving.routes import build_chat_router
from dllm_planners.serving.service import ChatService
from dllm_planners.trace.manifest import ROOT

logger = logging.getLogger(__name__)

WEB_ORIGIN = "http://localhost:3000"
ALLOWED_HOSTS = ["127.0.0.1", "localhost", "testserver"]  # blocks DNS rebinding (ADR-0012)
DEFAULT_RUNS_DIR = ROOT / "runs"
DEFAULT_RESULTS_DIR = ROOT / "results"
DEFAULT_CONFIGS_DIR = ROOT / "configs" / "experiments"
DEFAULT_DATASETS_DIR = ROOT / "datasets"
DEFAULT_REPORTS_DIR = ROOT / "reports"
DEFAULT_VAULT_EXPERIMENTS_DIR = ROOT / "vault" / "30-experiments"
DEFAULT_WALKTHROUGH_CONFIG = ROOT / "configs" / "walkthrough.yaml"


async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


async def unreadable_run_handler(request: Request, exc: Exception) -> JSONResponse:
    """Reading a run touches files this code did not write: a missing key, bad JSON, a failed
    schema or an OS error means a corrupt run. One mapping for every route."""
    logger.warning("unreadable run data on %s: %r", request.url.path, exc)
    detail = f"run data is unreadable ({type(exc).__name__}: {exc})"
    return JSONResponse(status_code=CorruptRun.status_code, content={"detail": detail})


def create_app(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    tokenizer_loader: TokenizerLoader = load_registry_tokenizer,
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    configs_dir: Path = DEFAULT_CONFIGS_DIR,
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    registry_path: Path = REGISTRY_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    vault_experiments_dir: Path = DEFAULT_VAULT_EXPERIMENTS_DIR,
    chat: ChatService | None = None,
    agent_sessions_dir: Path | None = None,
    persona_sessions_dir: Path | None = None,
    chat_dir: Path | None = None,
    walkthrough_config: Path | None = None,
    warm_chat_stats: bool = False,
) -> FastAPI:
    app = FastAPI(
        title="dllm-planners trace API",
        version=API_VERSION,
        description=(
            "Read-only research API over runs/, results/, configs/experiments/ and datasets/ "
            "(local, 127.0.0.1, no auth; ADR-0012, ADR-0013)."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[WEB_ORIGIN],
        # POST only with the chat routes (ADR-0015, proposed); the read-only API stays GET
        allow_methods=["GET", "POST"] if chat is not None else ["GET"],
        allow_headers=["*"],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
    app.add_exception_handler(ApiError, api_error_handler)
    # ValueError covers pydantic's too; TypeError and AttributeError come from data of the wrong
    # shape (a list where a mapping was expected).
    for unreadable in (OSError, KeyError, ValueError, TypeError, AttributeError):
        app.add_exception_handler(unreadable, unreadable_run_handler)
    roots = BenchRoots(
        runs=Path(runs_dir),
        results=Path(results_dir),
        configs=Path(configs_dir),
        datasets=Path(datasets_dir),
        registry=Path(registry_path),
    )
    tokenizers = TokenizerCache(tokenizer_loader)
    app.include_router(build_router(Path(runs_dir), tokenizers, roots))
    # the Benchmarks overview: results/<study>/ folders, reports/ PDFs, vault experiment notes
    app.include_router(
        build_studies_router(
            StudyRoots(
                results=Path(results_dir),
                reports=Path(reports_dir),
                vault_experiments=Path(vault_experiments_dir),
                repo=ROOT,
            )
        )
    )
    agent_root = Path(agent_sessions_dir or Path(runs_dir) / "agent-sessions")
    persona_root = Path(persona_sessions_dir or Path(runs_dir) / "persona-sessions")
    app.include_router(build_session_router(agent_root, persona_root))
    # the chat store is read with no model: past chats and session replies stay readable
    app.include_router(
        build_chat_store_router(
            Path(chat_dir or Path(runs_dir) / "chat"),
            tokenizers,
            agent_root,
            persona_root,
            warm=warm_chat_stats,
        )
    )
    app.include_router(
        build_walkthrough_router(Path(walkthrough_config or DEFAULT_WALKTHROUGH_CONFIG), tokenizers)
    )
    if chat is not None:
        app.include_router(build_chat_router(chat, tokenizers))
    return app
