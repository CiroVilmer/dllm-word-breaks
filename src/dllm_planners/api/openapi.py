"""The committed OpenAPI document (web/openapi.json) and how it is written."""

import json
from pathlib import Path

from fastapi import FastAPI

from dllm_planners.api.app import create_app
from dllm_planners.trace.manifest import ROOT

OPENAPI_PATH = ROOT / "web" / "openapi.json"


class _ExportChat:
    """Stands in for a `ChatService` so the chat routes reach the document: building the router
    touches no attribute, and the export never calls a route."""


def export_app() -> FastAPI:
    """The app as documented: the read-only routes plus the chat routes (ADR-0015, proposed)."""
    return create_app(chat=_ExportChat())  # type: ignore[arg-type]


def openapi_text(app: FastAPI | None = None) -> str:
    """Canonical text: sorted keys, two-space indent, LF, trailing newline."""
    document = (app or export_app()).openapi()
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_openapi(path: Path = OPENAPI_PATH) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(openapi_text())
