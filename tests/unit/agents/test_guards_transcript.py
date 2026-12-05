"""Agent limits, the CLI approval gate and the session transcript."""

import pytest

from dllm_planners.agents.guards import Limits, always, cli_approval
from dllm_planners.agents.transcript import Transcript


def _answers(*values):
    it = iter(values)
    return lambda _prompt: next(it)


def test_cli_approval_yes_no_eof():
    gate = cli_approval(input_fn=_answers("y", " YES ", "n", ""), print_fn=lambda *a: None)
    assert [gate("generate", {"prompt": "x"}, 4) for _ in range(4)] == [True, True, False, False]

    def closed(_prompt):
        raise EOFError

    assert cli_approval(input_fn=closed, print_fn=lambda *a: None)("generate", {}, 4) is False


def test_cli_approval_shows_the_call():
    shown = []
    cli_approval(input_fn=_answers("n"), print_fn=shown.append)("generate", {"tau": 0.9}, 4)
    text = " ".join(map(str, shown))
    assert "generate" in text and "0.9" in text and "4" in text


def test_always_and_limit_defaults():
    assert always(True)("generate", {}, 9) is True
    assert always(False)("generate", {}, 1) is False
    limits = Limits()
    assert (limits.max_turns, limits.max_agent_tokens, limits.max_prompt_tokens) == (
        12,
        8000,
        24000,
    )
    assert (limits.free_generations, limits.max_tool_result_chars) == (3, 8000)
    assert limits.allowed_tools is None
    with pytest.raises(AttributeError):
        limits.max_turns = 1  # frozen


def test_transcript_roundtrip(tmp_path):
    t = Transcript(tmp_path / "session" / "transcript.jsonl")
    t.write("start", task="q")
    t.write("end", stop_reason="answered")
    events = t.events()
    assert [e["kind"] for e in events] == ["start", "end"]
    assert events[0]["task"] == "q" and all("t" in e for e in events)


def test_transcript_is_json_lines_with_unicode(tmp_path):
    path = tmp_path / "t.jsonl"
    Transcript(path).write("model_output", raw="¿más?")
    assert "¿más?" in path.read_text(encoding="utf-8")


class FakeApprovals:
    """What `web_approval` calls on the server client: create, then poll one approval."""

    def __init__(self, statuses, *, fail_create=False, fail_poll=False):
        self.statuses = list(statuses)
        self.created = []
        self.fail_create = fail_create
        self.fail_poll = fail_poll

    def create_approval(self, **body):
        if self.fail_create:
            from dllm_planners.agents.client import ServerUnavailable

            raise ServerUnavailable("down")
        self.created.append(body)
        return {"id": "a1", "status": "pending"}

    def approval(self, approval_id):
        if self.fail_poll:
            raise RuntimeError("boom")
        return {"id": approval_id, "status": self.statuses.pop(0)}


def web_gate(server, **kw):
    from dllm_planners.agents.guards import web_approval

    return web_approval(server, "s1", timeout_s=30, poll_s=0, sleep=lambda _s: None, **kw)


def test_web_approval_waits_for_the_decision():
    server = FakeApprovals(["pending", "pending", "approved"])
    assert web_gate(server)("generate", {"tau": 0.9}, 4) is True
    assert server.created == [
        {
            "session": "s1",
            "tool": "generate",
            "arguments": {"tau": 0.9},
            "number": 4,
            "timeout_s": 30,
        }
    ]


def test_web_approval_rejected_or_expired_is_a_no():
    assert web_gate(FakeApprovals(["rejected"]))("generate", {}, 4) is False
    assert web_gate(FakeApprovals(["pending", "expired"]))("generate", {}, 4) is False


def test_web_approval_fails_closed():
    assert web_gate(FakeApprovals([], fail_create=True))("generate", {}, 4) is False
    assert web_gate(FakeApprovals([], fail_poll=True))("generate", {}, 4) is False


def test_web_approval_gives_up_at_its_own_deadline():
    """Even if the server never says expired, the agent stops waiting after timeout_s."""
    from dllm_planners.agents.guards import web_approval

    t = {"now": 0.0}

    def sleep(s):
        t["now"] += 10

    server = FakeApprovals(["pending"] * 100)
    gate = web_approval(server, "s1", timeout_s=30, poll_s=1, sleep=sleep, clock=lambda: t["now"])
    assert gate("generate", {}, 4) is False
    assert len(server.statuses) > 90  # it stopped polling soon after the deadline


def test_web_approval_tells_the_operator_where_to_answer():
    shown = []
    web_gate(FakeApprovals(["approved"]), print_fn=shown.append)("generate", {}, 4)
    assert any("/agents" in str(line) for line in shown)


def test_web_approval_honours_a_click_just_before_the_expiry():
    """The queue's verdict wins: an approval clicked between the gate's last poll and the
    server's expiry reads as approved on the queue, so the agent must run it too (the gate polls
    a little past its own deadline and reads the status once more)."""
    from dllm_planners.agents.guards import web_approval

    t = {"now": 0.0}

    def sleep(s):
        t["now"] += 10

    # pending at t=10, 20, 30; the person clicked at t=29.9; the read after the deadline sees it
    server = FakeApprovals(["pending", "pending", "pending", "approved"])
    gate = web_approval(
        server, "s1", timeout_s=30, poll_s=1, sleep=sleep, clock=lambda: t["now"], grace_s=0
    )
    assert gate("generate", {}, 4) is True
    assert server.statuses == []


def test_web_approval_still_pending_after_the_final_read_is_a_no():
    from dllm_planners.agents.guards import web_approval

    t = {"now": 0.0}

    def sleep(s):
        t["now"] += 10

    server = FakeApprovals(["pending"] * 5)
    gate = web_approval(
        server, "s1", timeout_s=30, poll_s=1, sleep=sleep, clock=lambda: t["now"], grace_s=0
    )
    assert gate("generate", {}, 4) is False
