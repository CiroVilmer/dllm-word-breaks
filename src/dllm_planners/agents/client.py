"""Thin HTTP client of the local server (`scripts/serve.py --chat-model KEY`): chat routes under
/api/chat and the read-only experiment routes. Errors become two exceptions the tools map to
error dicts: the server cannot be reached, or it answered with an error."""

from __future__ import annotations

import time
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


class ServerUnavailable(Exception):
    """The server cannot be reached (not running, wrong port)."""


class ServerError(Exception):
    """The server answered with an error status; the message is its `detail`."""

    def __init__(self, status_code: int, detail: Any) -> None:
        super().__init__(f"server answered {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


class ServerClient:
    def __init__(self, http: httpx.Client) -> None:
        self.http = http

    @classmethod
    def connect(cls, base_url: str = DEFAULT_BASE_URL, timeout_s: float = 30) -> ServerClient:
        return cls(httpx.Client(base_url=base_url, timeout=timeout_s))

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            resp = self.http.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            raise ServerUnavailable(f"cannot reach {self.http.base_url}: {exc}") from exc
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail")
            except ValueError:
                detail = resp.text
            raise ServerError(resp.status_code, detail)
        return resp

    def _json(self, method: str, path: str, **kwargs) -> Any:
        return self._request(method, path, **kwargs).json()

    def info(self) -> dict:
        return self._json("GET", "/api/chat/info")

    def planners(self) -> dict:
        return self._json("GET", "/api/chat/planners")

    def new_conversation(self) -> str:
        return self._json("POST", "/api/chat/conversations")["conversation_id"]

    def post_turn(self, cid: str, content: str, settings: dict, isolated: bool = False) -> str:
        body = {"content": content, "settings": settings, "isolated": isolated}
        return self._json("POST", f"/api/chat/conversations/{cid}/turns", json=body)["request_id"]

    def wait_record(self, rid: str, *, poll_s: float = 0.2, timeout_s: float = 600) -> dict:
        """The request's record once it has finished (polls while the server answers 202)."""
        deadline = time.monotonic() + timeout_s
        while True:
            resp = self._request("GET", f"/api/chat/requests/{rid}")
            if resp.status_code != 202:
                return resp.json()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"request {rid} still pending after {timeout_s} s")
            time.sleep(poll_s)

    def finished_record(self, rid: str) -> dict | None:
        """The request's record if it has finished, None while it is queued or running."""
        resp = self._request("GET", f"/api/chat/requests/{rid}")
        return None if resp.status_code == 202 else resp.json()

    def load_model(self, settings: dict, *, timeout_s: float = 1800) -> float:
        """Ask the server to load its model now; the seconds it took there."""
        body = {"settings": settings}
        out = self._json("POST", "/api/chat/model/load", json=body, timeout=timeout_s)
        return float(out["seconds"])

    def release_model(self, *, timeout_s: float = 600, hold: bool = True) -> float:
        """Ask the server to drop its model and free the GPU; the seconds it took there. With
        `hold`, the server refuses jobs until the next `load_model` (the GPU is lent)."""
        params = {"hold": "true" if hold else "false"}
        out = self._json("POST", "/api/chat/model/release", params=params, timeout=timeout_s)
        return float(out["seconds"])

    def bundle(self, rid: str) -> dict:
        resp = self._request("GET", f"/api/chat/requests/{rid}/bundle")
        if resp.status_code != 200:  # 202: still queued or running
            raise ServerError(resp.status_code, f"request {rid} is still pending")
        return resp.json()

    def create_approval(self, **body: Any) -> dict:
        """Ask a person on the web page (`serving/approvals.py`)."""
        return self._json("POST", "/api/chat/approvals", json=body)

    def approval(self, approval_id: str) -> dict:
        return self._json("GET", f"/api/chat/approvals/{approval_id}")

    def experiment(self, name: str) -> dict:
        return self._json("GET", f"/api/experiments/{name}")

    def experiment_prompts(self, name: str) -> list[dict]:
        return self._json("GET", f"/api/experiments/{name}/prompts")
