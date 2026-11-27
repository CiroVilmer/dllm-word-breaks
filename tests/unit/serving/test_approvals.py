"""ApprovalQueue: the chat server's queue of human approvals for an agent's costly calls
(engineering project, spec phase 4: "CLI prompt or a page button")."""

import json

import pytest

from dllm_planners.api.errors import Conflict, NotFound
from dllm_planners.serving.approvals import ApprovalQueue


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def make(tmp_path, clock=None):
    return ApprovalQueue(tmp_path / "approvals.jsonl", clock=clock or Clock())


def ask(queue, **kw):
    args = {
        "session": "20261127-adhoc",
        "tool": "generate",
        "arguments": {"prompt": "hola"},
        "number": 4,
        "timeout_s": 60,
    }
    return queue.create(**{**args, **kw})


def test_a_new_request_is_pending_until_decided(tmp_path):
    queue = make(tmp_path)
    item = ask(queue)
    assert item["status"] == "pending" and item["tool"] == "generate" and item["number"] == 4
    assert [a["id"] for a in queue.list(status="pending")] == [item["id"]]
    decided = queue.decide(item["id"], approved=True)
    assert decided["status"] == "approved"
    assert queue.get(item["id"])["status"] == "approved"
    assert queue.list(status="pending") == []


def test_a_rejection_is_recorded(tmp_path):
    queue = make(tmp_path)
    item = ask(queue)
    assert queue.decide(item["id"], approved=False)["status"] == "rejected"


def test_deciding_twice_is_a_conflict(tmp_path):
    queue = make(tmp_path)
    item = ask(queue)
    queue.decide(item["id"], approved=False)
    with pytest.raises(Conflict):
        queue.decide(item["id"], approved=True)


def test_an_unanswered_request_expires_and_cannot_be_approved_late(tmp_path):
    clock = Clock()
    queue = make(tmp_path, clock)
    item = ask(queue, timeout_s=60)
    clock.t += 61
    assert queue.get(item["id"])["status"] == "expired"
    assert queue.list(status="pending") == []
    with pytest.raises(Conflict):
        queue.decide(item["id"], approved=True)


def test_unknown_id_is_not_found(tmp_path):
    with pytest.raises(NotFound):
        make(tmp_path).get("nope")
    with pytest.raises(NotFound):
        make(tmp_path).decide("nope", approved=True)


def test_requests_and_decisions_survive_a_restart(tmp_path):
    queue = make(tmp_path)
    a, b = ask(queue), ask(queue, number=5)
    queue.decide(a["id"], approved=True)
    again = make(tmp_path)
    assert again.get(a["id"])["status"] == "approved"
    assert again.get(b["id"])["status"] == "pending"
    lines = (tmp_path / "approvals.jsonl").read_text().splitlines()
    assert [json.loads(line)["kind"] for line in lines] == ["created", "created", "decided"]


def test_a_truncated_last_line_is_skipped(tmp_path):
    queue = make(tmp_path)
    item = ask(queue)
    with (tmp_path / "approvals.jsonl").open("a") as f:
        f.write('{"kind": "decided", "id"')
    assert make(tmp_path).get(item["id"])["status"] == "pending"


def test_list_is_newest_first(tmp_path):
    clock = Clock()
    queue = make(tmp_path, clock)
    first = ask(queue)
    clock.t += 1
    second = ask(queue)
    assert [a["id"] for a in queue.list()] == [second["id"], first["id"]]


def test_timeout_must_be_positive_and_bounded(tmp_path):
    with pytest.raises(ValueError):
        ask(make(tmp_path), timeout_s=0)
    with pytest.raises(ValueError):
        ask(make(tmp_path), timeout_s=10**6)
