"""FastAPI app of the trace viewer (ADR-0012): read-only, local (127.0.0.1), over runs/.

`create_app` has no side effects: it reads nothing and loads no model or tokenizer, so the OpenAPI
export and the tests can call it freely."""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from dllm_planners.api.errors import ApiError
from dllm_planners.api.models import API_VERSION
from dllm_planners.api.routes import build_router
from dllm_planners.api.tokenizers import TokenizerCache, TokenizerLoader, load_registry_tokenizer
from dllm_planners.trace.manifest import ROOT

WEB_ORIGIN = "http://localhost:3000"
DEFAULT_RUNS_DIR = ROOT / "runs"


async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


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
    app.add_exception_handler(ApiError, api_error_handler)
    app.include_router(build_router(Path(runs_dir), TokenizerCache(tokenizer_loader)))
    return app
