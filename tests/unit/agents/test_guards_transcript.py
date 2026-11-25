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
