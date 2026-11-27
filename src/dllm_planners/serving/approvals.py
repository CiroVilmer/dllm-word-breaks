"""Human approvals for an agent's costly calls, answered from the web page (engineering project,
spec phase 4: "any `generate` beyond a small free quota pauses for human approval (CLI prompt or
a page button)"; the page button chosen by Franco, 2026-11-27).

The agent (`agents/guards.py` `web_approval`) creates a request and polls it; a person approves
or rejects it on `/agents`. A request nobody answers before `expires_at` reads as `expired` and
can no longer be approved, so a late click never runs anything: the agent counts it as a no.
Every request and decision is appended to one JSON lines file inside the chat store
(ADR-0015, proposed: no writes outside the server's folder), and the queue is rebuilt from it on
start. Local only (127.0.0.1, no auth), like the rest of the server."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dllm_planners.api.errors import Conflict, NotFound
from dllm_planners.serving.types import new_request_id

MAX_TIMEOUT_S = 3600.0


class ApprovalQueue:
    def __init__(self, path: Path, *, clock: Callable[[], float] = time.time) -> None:
        self.path = path
        self.clock = clock
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a line cut by a crash mid-write
            if row.get("kind") == "created" and isinstance(row.get("item"), dict):
                self._items[row["item"]["id"]] = dict(row["item"])
            elif row.get("kind") == "decided" and row.get("id") in self._items:
                self._items[row["id"]].update(
                    status=row["status"], decided_at=row.get("decided_at")
                )

    def _append(self, row: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _view(self, item: dict[str, Any]) -> dict[str, Any]:
        out = dict(item)
        if out["status"] == "pending" and self.clock() >= out["expires_at"]:
            out["status"] = "expired"
        return out

    def create(
        self, *, session: str, tool: str, arguments: dict, number: int, timeout_s: float
    ) -> dict[str, Any]:
        if not 0 < timeout_s <= MAX_TIMEOUT_S:
            raise ValueError(f"timeout_s must be in (0, {MAX_TIMEOUT_S:g}], got {timeout_s}")
        now = self.clock()
        item = {
            "id": new_request_id(),
            "session": session,
            "tool": tool,
            "arguments": arguments,
            "number": number,
            "status": "pending",
            "created_at": now,
            "expires_at": now + timeout_s,
            "decided_at": None,
        }
        with self._lock:
            self._append({"kind": "created", "item": item})
            self._items[item["id"]] = item
        return dict(item)

    def get(self, approval_id: str) -> dict[str, Any]:
        with self._lock:
            item = self._items.get(approval_id)
            if item is None:
                raise NotFound(f"approval {approval_id!r} not found")
            return self._view(item)

    def list(self, *, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            views = [self._view(item) for item in self._items.values()]
        views.sort(key=lambda a: a["created_at"], reverse=True)
        return [v for v in views if status is None or v["status"] == status]

    def decide(self, approval_id: str, *, approved: bool) -> dict[str, Any]:
        with self._lock:
            item = self._items.get(approval_id)
            if item is None:
                raise NotFound(f"approval {approval_id!r} not found")
            current = self._view(item)["status"]
            if current != "pending":
                raise Conflict(f"approval {approval_id!r} is already {current}")
            status = "approved" if approved else "rejected"
            now = self.clock()
            self._append(
                {"kind": "decided", "id": approval_id, "status": status, "decided_at": now}
            )
            item.update(status=status, decided_at=now)
            return dict(item)
