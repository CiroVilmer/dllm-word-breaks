"""The lm-eval replay model, the stop cuts and the revision check, without running an evaluation
and without network."""

from types import SimpleNamespace

import pytest

pytest.importorskip("lm_eval")

from lm_eval.api.instance import Instance  # noqa: E402

from dllm_planners.scoring import lm_eval_replay  # noqa: E402
from dllm_planners.scoring.lm_eval_replay import (  # noqa: E402
    LM_EVAL_VERSION,
    REPLAY_MODEL_NAME,
    UNSUPPORTED_TASKS,
    ItemScore,
    ReplayLM,
    RevisionMismatchError,
    cut_at_stops,
    cut_at_until,
    ifeval_instructions,
    instruction_kind,
    load_tasks,
    loaded_revision,
    pinned_spec,
    score_outputs,
    scoring_text,
)
from tests.support.word_traces import STOP_TEXT, make_manifest, make_result, toks  # noqa: E402

SHA = "b2f13d426afe3be8d69a7e739b36724db8b66bbc"
OTHER = "0123456789abcdef0123456789abcdef01234567"


def _request(task: str, doc_id: int, context: str = "prompt", doc=None) -> Instance:
    return Instance(
        request_type="generate_until",
        doc=doc if doc is not None else {"question": "q"},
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


def test_replay_checks_the_request_doc_against_the_expected_one():
    lm = ReplayLM({("t", 0): "a"}, expected_docs={("t", 0): {"question": "Q1"}})
    assert lm.generate_until([_request("t", 0, doc={"question": "Q1"})]) == ["a"]
    with pytest.raises(RuntimeError, match="alignment"):
        lm.generate_until([_request("t", 0, doc={"question": "Q3"})])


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
    ("text", "until", "expected"),
    [
        (
            "La respuesta es 5.\n\nPregunta: otra",
            ["Pregunta:", "</s>"],
            ("La respuesta es 5.\n\n", "Pregunta:"),
        ),
        ("x </s> y Pregunta: z", ["Pregunta:", "</s>"], ("x ", "</s>")),
        ("no stop here", ["Pregunta:"], ("no stop here", None)),
        ("anything", [], ("anything", None)),
        ("anything", None, ("anything", None)),
        ("Pregunta: at start", ["Pregunta:"], ("", "Pregunta:")),
        ("one\ntwo", "\n", ("one", "\n")),  # a single string, wrapped like lm-eval does
    ],
)
def test_cut_at_until_takes_the_earliest_stop(text, until, expected):
    assert cut_at_until(text, until) == expected


def test_cut_at_until_agrees_with_lm_eval_postprocessing():
    from lm_eval.models.utils import postprocess_generated_text

    for text, until in [
        ("x </s> y Pregunta: z", ["Pregunta:", "</s>"]),
        ("a\nb", "\n"),
        ("no stop", ["Q:"]),
    ]:
        assert cut_at_until(text, until)[0] == postprocess_generated_text(text, until, None)


def test_cut_at_stops_is_a_deprecated_alias():
    assert cut_at_stops is cut_at_until


def test_pinned_spec_overrides_each_leaf_task():
    spec = pinned_spec(["a", "b"], "f" * 40)
    assert spec["task"] == [
        {"task": "a", "dataset_kwargs": {"revision": "f" * 40}},
        {"task": "b", "dataset_kwargs": {"revision": "f" * 40}},
    ]
    with pytest.raises(ValueError, match="40-character"):
        pinned_spec(["a"], "main")


def _fake_task(*dirs: str):
    splits = {
        f"s{i}": SimpleNamespace(cache_files=[{"filename": f"/cache/x___y/es/0.0.0/{d}/a.arrow"}])
        for i, d in enumerate(dirs)
    }
    return SimpleNamespace(dataset=splits, config=SimpleNamespace(task="fake"))


def test_loaded_revision_reads_the_arrow_cache_directory():
    assert loaded_revision(_fake_task(SHA, SHA)) == SHA


def test_a_dataset_from_another_cached_revision_is_refused():
    # what datasets does on a Hub error or offline: load the latest cached revision instead
    from dllm_planners.scoring.lm_eval_replay import _check_revision

    with pytest.raises(RevisionMismatchError, match=OTHER):
        _check_revision(_fake_task(SHA), OTHER)
    with pytest.raises(RevisionMismatchError, match="several"):
        loaded_revision(_fake_task(SHA, OTHER))
    with pytest.raises(RevisionMismatchError, match="no cache files"):
        loaded_revision(SimpleNamespace(dataset={}, config=SimpleNamespace(task="fake")))


def test_ifeval_es_is_no_longer_refused():
    assert "ifeval_es" not in UNSUPPORTED_TASKS


def test_a_task_in_unsupported_tasks_is_refused_before_loading(monkeypatch):
    monkeypatch.setitem(lm_eval_replay.UNSUPPORTED_TASKS, "some_task", "needs an approval")
    with pytest.raises(NotImplementedError, match="needs an approval"):
        load_tasks(["mgsm_native_cot_es", "some_task"], revision=SHA)


def test_instruction_kind_strips_the_ifeval_es_language_prefix():
    assert instruction_kind("es:length_constraints:number_words") == "length_constraints"
    assert instruction_kind("length_constraints:number_words") == "length_constraints"
    assert instruction_kind("es:language:response_language") == "language"
    assert instruction_kind("language:response_language") == "language"
    with pytest.raises(ValueError, match="not an IFEval instruction id"):
        instruction_kind("number_words")


def _ifeval_row(ids, strict, loose):
    return ItemScore(
        item_id="x",
        task="ifeval_es",
        doc_id=0,
        response="r",
        stop_cut=None,
        scores={
            "prompt_level_strict_acc,none": all(strict),
            "inst_level_strict_acc,none": strict,
            "prompt_level_loose_acc,none": all(loose),
            "inst_level_loose_acc,none": loose,
        },
        extracted={},
        doc={"instruction_id_list": ids},
    )


def test_ifeval_instructions_drop_language_and_length_with_or_without_prefix():
    for prefix in ("es:", ""):
        ids = [
            f"{prefix}punctuation:no_comma",
            f"{prefix}language:response_language",
            f"{prefix}length_constraints:number_words",
            f"{prefix}detectable_format:title",
        ]
        row = _ifeval_row(ids, [True, False, False, True], [True, False, True, True])
        assert ifeval_instructions(row) == [
            (ids[0], True, True),
            (ids[1], False, False),
            (ids[2], False, True),
            (ids[3], True, True),
        ]
        kept = ifeval_instructions(row, exclude_kinds=("language", "length_constraints"))
        assert kept == [(ids[0], True, True), (ids[3], True, True)]
        # the prompt fails with every instruction, passes without language/length ones
        assert not row.scores["prompt_level_strict_acc,none"]
        assert all(s for _, s, _ in kept)
    only_lang = _ifeval_row(["es:language:response_language"], [False], [False])
    assert ifeval_instructions(only_lang, exclude_kinds=["language"]) == []


def test_ifeval_instructions_refuses_a_length_mismatch():
    row = _ifeval_row(["es:punctuation:no_comma"], [True, False], [True, False])
    with pytest.raises(ValueError, match="1 instructions but 2 scores"):
        ifeval_instructions(row)


def test_scoring_registered_tasks_needs_a_revision():
    with pytest.raises(ValueError, match="revision is required"):
        score_outputs("mgsm_native_cot_es", {"a": "x"}, key=lambda t, i, d: str(i))


def test_scoring_text_drops_the_stop_token_and_what_follows():
    result = make_result(toks("La", "respuesta", "es", "5."), after_stop=[(" basura", 9)])
    assert result["output_text"].endswith(STOP_TEXT + " basura")
    assert scoring_text(result, make_manifest()) == "La respuesta es 5."


def test_scoring_text_keeps_an_output_without_stop_token():
    result = make_result(toks("sin", "fin"), stop=False)
    assert scoring_text(result, make_manifest()) == "sin fin"
