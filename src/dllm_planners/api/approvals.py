"""The human approval of the web's benchmark results (approvals.yaml next to this module).

Read once per process. A missing or malformed file means no approval: the pages then fall back to
the HUMAN_APPROVED markers alone, which is the conservative reading."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

from dllm_planners.api.models import WebApproval

APPROVALS_FILE = Path(__file__).with_name("approvals.yaml")
REQUIRED = ("approved_by", "date", "scope")


def read_approval(path: Path = APPROVALS_FILE) -> WebApproval | None:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(raw, dict) or not all(str(raw.get(key) or "").strip() for key in REQUIRED):
        return None
    statement = raw.get("statement")
    return WebApproval(
        approved_by=str(raw["approved_by"]).strip(),
        date=str(raw["date"]).strip(),
        scope=str(raw["scope"]).strip(),
        statement=str(statement).strip() if statement else None,
        source="src/dllm_planners/api/approvals.yaml",
    )


@cache
def web_approval() -> WebApproval | None:
    return read_approval()
