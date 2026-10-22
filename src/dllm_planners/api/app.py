"""FastAPI app of the trace viewer (ADR-0012): read-only, local (127.0.0.1), over runs/.

`create_app` has no side effects: it reads nothing and loads no model or tokenizer, so the OpenAPI
export and the tests can call it freely."""

import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from dllm_planners.api.errors import ApiError, CorruptRun
from dllm_planners.api.models import API_VERSION
from dllm_planners.api.routes import build_router
from dllm_planners.api.tokenizers import TokenizerCache, TokenizerLoader, load_registry_tokenizer
from dllm_planners.trace.manifest import ROOT

logger = logging.getLogger(__name__)

WEB_ORIGIN = "http://localhost:3000"
ALLOWED_HOSTS = ["127.0.0.1", "localhost", "testserver"]  # blocks DNS rebinding (ADR-0012)
DEFAULT_RUNS_DIR = ROOT / "runs"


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
) -> FastAPI:
    app = FastAPI(
        title="dllm-planners trace API",
        version=API_VERSION,
        description="Read-only research API over runs/ (local, 127.0.0.1, no auth; ADR-0012).",
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=[WEB_ORIGIN], allow_methods=["GET"], allow_headers=["*"]
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
    app.add_exception_handler(ApiError, api_error_handler)
    for unreadable in (OSError, KeyError, ValueError):  # ValueError covers pydantic's too
        app.add_exception_handler(unreadable, unreadable_run_handler)
    app.include_router(build_router(Path(runs_dir), TokenizerCache(tokenizer_loader)))
    return app
