import pytest

from dllm_planners.api.concepts import CONCEPTS, concepts_for
from dllm_planners.trace.manifest import ROOT

IDS = [
    "tool",
    "agent-loop",
    "harness",
    "mcp",
    "memory-state",
    "guardrails",
    "human-in-the-loop",
    "planning",
    "evaluation",
    "multi-agent",
    "observability",
]


def test_ids_and_paths():
    assert [c.id for c in CONCEPTS] == IDS
    for concept in CONCEPTS:
        assert concept.name_es and concept.name_en and concept.definition_es
        assert concept.code, concept.id
        for path in concept.code:
            assert (ROOT / path).exists(), (concept.id, path)


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ({"kind": "start"}, ["harness", "observability"]),
        ({"kind": "model_output", "tool_calls": []}, ["agent-loop"]),
        ({"kind": "model_output", "tool_calls": [{"name": "x"}]}, ["tool", "agent-loop"]),
        ({"kind": "plan", "text": "p"}, ["planning"]),
        ({"kind": "tool_call", "tool": "list_planners"}, ["tool"]),
        (
            {"kind": "tool_result", "tool": "read_results", "result": {"rows": []}},
            ["tool", "memory-state"],
        ),
        (
            {
                "kind": "tool_result",
                "tool": "zz",
                "result": {"error": "tool zz is not allowed (allowed: a)"},
            },
            ["tool", "memory-state", "guardrails"],
        ),
        (
            {
                "kind": "tool_result",
                "tool": "generate",
                "result": {"error": "denied by the human operator: x"},
            },
            ["tool", "memory-state", "human-in-the-loop"],
        ),
        ({"kind": "tool_result", "tool": None, "malformed": "bad json"}, ["tool", "memory-state"]),
        (
            {"kind": "guard", "gate": "generate", "approved": False},
            ["guardrails", "human-in-the-loop"],
        ),
        ({"kind": "guard", "stop_reason": "max_turns"}, ["guardrails"]),
        ({"kind": "end", "stop_reason": "answered"}, ["observability"]),
        ({"kind": "model_input", "messages": []}, ["memory-state"]),
    ],
)
def test_agent_rules(event, expected):
    assert concepts_for("agent", event) == expected


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("start", ["harness", "multi-agent"]),
        ("message", ["memory-state", "multi-agent"]),
        ("posted", ["multi-agent"]),
        ("reply", ["multi-agent", "observability"]),
        ("persona_end", ["multi-agent"]),
        ("warning", ["guardrails"]),
        ("interrupt", ["guardrails", "human-in-the-loop"]),
        ("end", ["observability"]),
    ],
)
def test_persona_rules(kind, expected):
    assert concepts_for("persona", {"kind": kind}) == expected


def test_unknown_kind_is_empty():
    assert concepts_for("agent", {"kind": "zzz"}) == []
    assert concepts_for("persona", {"kind": "zzz"}) == []
