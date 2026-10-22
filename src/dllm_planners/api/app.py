"""FastAPI app of the trace viewer (ADR-0012): read-only, local (127.0.0.1), over runs/.

`create_app` has no side effects: it reads nothing and loads no model or tokenizer, so the
OpenAPI export and the tests can call it freely."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from dllm_planners.api.models import API_VERSION, Health
from dllm_planners.trace.manifest import ROOT, SCHEMA_VERSION

WEB_ORIGIN = "http://localhost:3000"
DEFAULT_RUNS_DIR = ROOT / "runs"


def gpu_available() -> bool:
    """True when CUDA is visible. Does not load any model."""
    import torch

    return bool(torch.cuda.is_available())


def create_app(runs_dir: Path = DEFAULT_RUNS_DIR) -> FastAPI:
    app = FastAPI(
        title="dllm-planners trace API",
        version=API_VERSION,
        description="Read-only research API over runs/ (local, 127.0.0.1, no auth; ADR-0012).",
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=[WEB_ORIGIN], allow_methods=["GET"], allow_headers=["*"]
    )
    app.state.runs_dir = Path(runs_dir)

    @app.get("/api/health", response_model=Health)
    def health() -> Health:
        return Health(
            api_version=API_VERSION,
            schema_version=SCHEMA_VERSION,
            gpu_available=gpu_available(),
            loaded_model=None,
        )

    return app
