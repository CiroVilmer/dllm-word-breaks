"""The lm-eval replay model and the stop-string cut, without running an evaluation."""

import pytest

pytest.importorskip("lm_eval")

from lm_eval.api.instance import Instance  # noqa: E402

from dllm_planners.scoring.lm_eval_replay import (  # noqa: E402
    LM_EVAL_VERSION,
    REPLAY_MODEL_NAME,
    ReplayLM,
    cut_at_stops,
    pinned_spec,
)


def _request(task: str, doc_id: int, context: str = "prompt") -> Instance:
    return Instance(
        request_type="generate_until",
        doc={"question": "q"},
        arguments=(context, {"until": ["Pregunta:"]}),
        idx=0,
        metadata=(task, doc_id, 1),
    )


def test_replay_returns_stored_output_by_task_and_doc_id_not_by_prompt():
    lm = ReplayLM({("t", 0): "a", ("t", 1): "b"})
    out = lm.generate_until([_request("t", 1, "any prompt"), _request("t", 0, "other prompt")])
    assert out == ["b", "a"]


def test_replay_raises_on_a_request_without_stored_output():
    lm = ReplayLM({("t", 0): "a"})
    with pytest.raises(KeyError, match="t.*doc_id 5"):
        lm.generate_until([_request("t", 5)])


def test_replay_refuses_loglikelihood():
    lm = ReplayLM({})
    with pytest.raises(NotImplementedError):
        lm.loglikelihood([])
    with pytest.raises(NotImplementedError):
        lm.loglikelihood_rolling([])


def test_replay_is_registered_in_lm_eval():
    from lm_eval.api.registry import get_model

    assert get_model(REPLAY_MODEL_NAME) is ReplayLM


def test_pinned_version_matches_installed():
    from importlib.metadata import version

    assert version("lm-eval") == LM_EVAL_VERSION


@pytest.mark.parametrize(
    ("text", "stops", "expected"),
    [
        (
            "La respuesta es 5.\n\nPregunta: otra",
            ["Pregunta:", "</s>"],
            ("La respuesta es 5.\n\n", "Pregunta:"),
        ),
        ("x </s> y Pregunta: z", ["Pregunta:", "</s>"], ("x ", "</s>")),
        ("no stop here", ["Pregunta:"], ("no stop here", None)),
        ("anything", [], ("anything", None)),
        ("Pregunta: at start", ["Pregunta:"], ("", "Pregunta:")),
    ],
)
def test_cut_at_stops_takes_the_earliest_stop(text, stops, expected):
    assert cut_at_stops(text, stops) == expected


def test_pinned_spec_overrides_each_leaf_task():
    spec = pinned_spec(["a", "b"], "f" * 40)
    assert spec["task"] == [
        {"task": "a", "dataset_kwargs": {"revision": "f" * 40}},
        {"task": "b", "dataset_kwargs": {"revision": "f" * 40}},
    ]
    with pytest.raises(ValueError, match="40-character"):
        pinned_spec(["a"], "main")
