"""Per-item scores from lm-eval 0.4.13 task definitions over stored outputs (the replay model).

The toy task is MGSM-es's generation config, filters and metric on a local JSON file, so it runs
offline. The real-dataset tests (MGSM es, MMLU-ProX-Lite es, IFEval, IFEval_es) need the pinned
dataset files in the HF cache and skip otherwise (like the tokenizer-cached tests); they force the
Hub offline, so they never contact it. IFEval_es also skips without its spaCy models or
iso639-lang."""

import json

import pytest

pytest.importorskip("lm_eval")

from dllm_planners.scoring.lm_eval_replay import (  # noqa: E402
    RevisionMismatchError,
    ifeval_instructions,
    load_tasks,
    score_outputs,
    score_results,
)
from tests.support.word_traces import make_manifest, make_result, toks  # noqa: E402

MGSM_FILTERS = [
    {
        "name": "strict-match",
        "filter": [
            {"function": "regex", "regex_pattern": r"La respuesta es (\-?[0-9\.\,]+)"},
            {"function": "take_first"},
        ],
    },
    {
        "name": "flexible-extract",
        "filter": [
            {
                "function": "regex",
                "group_select": -1,
                "regex_pattern": r"(-?[$0-9.,]{2,})|(-?[0-9]+)",
            },
            {"function": "take_first"},
        ],
    },
]

DOCS = [
    {"question": "Q0", "answer_number": 18},
    {"question": "Q1", "answer_number": 3},
    {"question": "Q2", "answer_number": 70000},
    {"question": "Q3", "answer_number": 7},
    {"question": "Q4", "answer_number": 4},
]

# toy-3 has no output, so the selection (0, 1, 2, 4) is not a prefix
OUTPUTS = {
    "toy-0": "9 * 2 = 18 dólares. La respuesta es 18.",
    "toy-1": "2 + 1, en total 3",
    "toy-2": "La respuesta es 5000.\n\nPregunta: otra. La respuesta es 70000.",
    "toy-4": "La respuesta es 4.",
}


def _key(task, doc_id, doc):
    return f"toy-{doc_id}"


@pytest.fixture(scope="module")
def toy_task(tmp_path_factory):
    path = tmp_path_factory.mktemp("toy") / "toy.jsonl"
    path.write_text("".join(json.dumps(d) + "\n" for d in DOCS), encoding="utf-8")
    return {
        "task": "toy_mgsm_es",
        "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"test": str(path)}},
        "test_split": "test",
        "output_type": "generate_until",
        "doc_to_text": "Pregunta: {{question}}\nRespuesta paso a paso:",
        "doc_to_target": "{{answer_number|string}}",
        "target_delimiter": " ",
        "generation_kwargs": {"until": ["Pregunta:", "</s>", "<|im_end|>"], "do_sample": False},
        "filter_list": MGSM_FILTERS,
        "metric_list": [
            {
                "metric": "exact_match",
                "aggregation": "mean",
                "higher_is_better": True,
                "ignore_case": True,
                "ignore_punctuation": True,
            }
        ],
    }


@pytest.fixture(scope="module")
def toy_rows(toy_task):
    return {r.item_id: r for r in score_outputs(toy_task, OUTPUTS, key=_key)}


@pytest.fixture(scope="module")
def toy_rows_until(toy_task):
    from langdetect import DetectorFactory

    DetectorFactory.seed = None
    rows = score_outputs(toy_task, OUTPUTS, key=_key, apply_until=True)
    return DetectorFactory.seed, {r.item_id: r for r in rows}


def test_per_item_scores_on_a_non_prefix_subset_keep_the_original_doc_ids(toy_rows):
    assert sorted(toy_rows) == ["toy-0", "toy-1", "toy-2", "toy-4"]
    assert [toy_rows[i].doc_id for i in sorted(toy_rows)] == [0, 1, 2, 4]
    assert [toy_rows[i].doc for i in sorted(toy_rows)] == [DOCS[0], DOCS[1], DOCS[2], DOCS[4]]
    assert all(r.task == "toy_mgsm_es" and r.revision is None for r in toy_rows.values())

    assert toy_rows["toy-0"].scores == {
        "exact_match,strict-match": 1.0,
        "exact_match,flexible-extract": 1.0,
    }
    # number only at the end: strict fails, flexible (last number) passes
    assert toy_rows["toy-1"].scores["exact_match,strict-match"] == 0.0
    assert toy_rows["toy-1"].extracted["strict-match"] == "[invalid]"
    assert toy_rows["toy-1"].scores["exact_match,flexible-extract"] == 1.0
    # without lm-eval's `until`, the last number comes from the invented next question
    assert toy_rows["toy-2"].scores["exact_match,flexible-extract"] == 1.0
    assert toy_rows["toy-2"].stop_cut == "Pregunta:"
    assert toy_rows["toy-2"].response == OUTPUTS["toy-2"]
    # the doc after the gap is scored against its own target
    assert toy_rows["toy-4"].scores["exact_match,strict-match"] == 1.0
    json.dumps([r.scores for r in toy_rows.values()])  # per-item rows serialise as-is


def test_apply_until_cuts_with_lm_eval_postprocessing(toy_rows_until):
    seed, rows = toy_rows_until
    assert seed == 0  # IFEval's language checks use langdetect: seeded
    assert rows["toy-2"].response == "La respuesta es 5000.\n\n"
    assert rows["toy-2"].scores["exact_match,flexible-extract"] == 0.0
    assert rows["toy-0"].stop_cut is None
    assert rows["toy-0"].scores["exact_match,flexible-extract"] == 1.0


def test_score_results_cuts_before_the_stop_token(toy_task):
    # the run's stop-token string ("<|stop|>") is removed before the filters see the text
    result = make_result(toks("La", "respuesta", "es", "18."), sample_id="toy-0")
    rows = score_results(toy_task, [(result, make_manifest())], key=_key)
    assert [(r.item_id, r.response) for r in rows] == [("toy-0", "La respuesta es 18.")]
    assert rows[0].scores["exact_match,strict-match"] == 1.0
    with pytest.raises(ValueError, match="two results"):
        score_results(toy_task, [(result, make_manifest())] * 2, key=_key)


def test_unknown_item_ids_are_an_error(toy_task):
    with pytest.raises(ValueError, match="toy-9"):
        score_outputs(toy_task, {**OUTPUTS, "toy-9": "x"}, key=_key)


def test_two_docs_with_the_same_key_are_an_error(toy_task):
    with pytest.raises(ValueError, match="same item id"):
        score_outputs(toy_task, OUTPUTS, key=lambda task, doc_id, doc: "toy-0")


MMLU_REVISION = "e82aafb9460529687d3c7e51b401d8dd1dd309dd"


def test_a_group_with_a_revision_is_refused_with_its_leaves():
    # lm-eval 0.4.13 would collapse the 14 subtasks into one task of 40 docs
    with pytest.raises(ValueError, match="mmlu_prox_lite_es_math") as err:
        load_tasks("mmlu_prox_lite_es", revision=MMLU_REVISION)
    assert str(err.value).count("mmlu_prox_lite_es_") == 14
    with pytest.raises(ValueError, match="groups/tags"):
        load_tasks(["mgsm_cot_native"], revision=MMLU_REVISION)  # a tag


# --- real datasets, from the HF cache only ------------------------------------------------

MGSM_REVISION = "b2f13d426afe3be8d69a7e739b36724db8b66bbc"
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
FAKE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _cached(repo: str, revision: str, files: list[str]) -> bool:
    from huggingface_hub import try_to_load_from_cache

    return all(
        isinstance(try_to_load_from_cache(repo, f, revision=revision, repo_type="dataset"), str)
        for f in files
    )


@pytest.fixture
def hub_offline(monkeypatch):
    """No Hub access: datasets and huggingface_hub read these flags at call time."""
    import datasets.config
    import huggingface_hub.constants

    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)


def _need_mgsm():
    files = ["es/test-00000-of-00001.parquet", "es/train-00000-of-00001.parquet"]
    if not _cached("juletxara/mgsm", MGSM_REVISION, files):
        pytest.skip("juletxara/mgsm (pinned revision) is not in the local HF cache")


def test_a_wrong_revision_is_refused_offline(hub_offline):
    # offline, datasets silently loads the latest cached revision; the check must catch it
    _need_mgsm()
    with pytest.raises(RevisionMismatchError, match=MGSM_REVISION):
        load_tasks("mgsm_native_cot_es", revision=FAKE_REVISION)


def test_real_mgsm_native_cot_es_pinned(hub_offline):
    _need_mgsm()
    # non-prefix pick, so the doc_id renumbering under `samples=` is exercised on real data
    outputs = {
        "mgsm-es-001": "Se necesitan 2 rollos azules y 1 blanco, en total 3",
        "mgsm-es-002": "La ganancia es 5000 dólares. La respuesta es 5000.",
        "mgsm-es-004": "La respuesta es 20.",
    }
    rows = score_outputs(
        "mgsm_native_cot_es",
        outputs,
        key=lambda task, doc_id, doc: f"mgsm-es-{doc_id:03d}",
        revision=MGSM_REVISION,
    )
    assert [(r.item_id, r.doc_id, r.doc["answer_number"], r.revision) for r in rows] == [
        ("mgsm-es-001", 1, 3, MGSM_REVISION),
        ("mgsm-es-002", 2, 70000, MGSM_REVISION),
        ("mgsm-es-004", 4, 20, MGSM_REVISION),
    ]
    scores = {r.item_id: r.scores for r in rows}
    assert scores == {
        "mgsm-es-001": {"exact_match,strict-match": 0.0, "exact_match,flexible-extract": 1.0},
        "mgsm-es-002": {"exact_match,strict-match": 0.0, "exact_match,flexible-extract": 0.0},
        "mgsm-es-004": {"exact_match,strict-match": 1.0, "exact_match,flexible-extract": 1.0},
    }


def test_real_mmlu_prox_lite_es_several_leaves_in_one_call(hub_offline):
    files = ["es/test-00000-of-00001.parquet", "es/validation-00000-of-00001.parquet"]
    if not _cached("li-lab/MMLU-ProX-Lite", MMLU_REVISION, files):
        pytest.skip("li-lab/MMLU-ProX-Lite (pinned revision) is not in the local HF cache")
    names = ["mmlu_prox_lite_es_math", "mmlu_prox_lite_es_law", "mmlu_prox_lite_es_biology"]
    tasks = load_tasks(names, revision=MMLU_REVISION)
    picks = {
        "mmlu_prox_lite_es_math": 3,
        "mmlu_prox_lite_es_law": 5,
        "mmlu_prox_lite_es_biology": 0,
    }
    outputs = {}
    for name, i in picks.items():
        doc = tasks[name].eval_docs[i]
        letter = doc["answer"] if name != "mmlu_prox_lite_es_law" else "Z"
        outputs[f"mmlu-es-{doc['question_id']}"] = f"Pensemos. La respuesta es ({letter})"
    rows = score_outputs(
        names, outputs, key=lambda t, i, d: f"mmlu-es-{d['question_id']}", revision=MMLU_REVISION
    )
    got = {r.task: (r.doc_id, r.scores["exact_match,custom-extract"]) for r in rows}
    assert got == {
        "mmlu_prox_lite_es_math": (3, 1.0),
        "mmlu_prox_lite_es_law": (5, 0.0),
        "mmlu_prox_lite_es_biology": (0, 1.0),
    }
    assert all(r.doc["category"] == r.task.removeprefix("mmlu_prox_lite_es_") for r in rows)


def test_real_ifeval_per_instruction_lists(hub_offline):
    if not _cached("google/IFEval", IFEVAL_REVISION, ["ifeval_input_data.jsonl"]):
        pytest.skip("google/IFEval (pinned revision) is not in the local HF cache")
    tasks = load_tasks("ifeval", revision=IFEVAL_REVISION)
    docs = [tasks["ifeval"].eval_docs[i] for i in (7, 300)]
    outputs = {f"ifeval-{d['key']}": "hello world, this is a short answer." for d in docs}
    rows = score_outputs(
        "ifeval", outputs, key=lambda t, i, d: f"ifeval-{d['key']}", revision=IFEVAL_REVISION
    )
    assert [r.doc_id for r in rows] == [7, 300]
    for row, doc in zip(rows, docs, strict=True):
        strict = row.scores["inst_level_strict_acc,none"]
        assert isinstance(strict, list) and len(strict) == len(doc["instruction_id_list"])
        assert row.scores["prompt_level_strict_acc,none"] == all(strict)
        assert row.doc["instruction_id_list"] == doc["instruction_id_list"]


# --- IFEval_es: spaCy models + iso639-lang + the pinned jsonl --------------------------------

IFEVAL_ES_REVISION = "9d595fc42ac6df86998633aaa79c2ab17dfb1851"
IFEVAL_ES_MODULES = ["spacy", "es_core_news_sm", "xx_sent_ud_sm", "ca_core_news_sm", "iso639"]

# doc_id -> fabricated output (docs 1, 14, 18, 33: a non-prefix pick)
IFEVAL_ES_OUTPUTS = {
    1: "Día uno: Tokio. Día dos: Kioto.",  # no_comma: satisfied
    14: " ".join(["palabra"] * 320),  # number_words less than 300: violated
    18: "Sí, las hamburguesas son bocadillos.",  # response_language cy: answered in Spanish
    33: "*Hi* y *Bye*.",  # letter o < 6, sentences < 6, 2 highlights: all satisfied
}


@pytest.fixture(scope="module")
def ifeval_es_task():
    import importlib.util

    missing = [m for m in IFEVAL_ES_MODULES if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(f"IFEval_es needs {missing} (uv sync installs the scoring group)")
    from iso639 import Lang  # noqa: F401  (iso639-lang; python-iso639 has no Lang)

    if not _cached("BSC-LT/IFEval_es", IFEVAL_ES_REVISION, ["data/test-00000-of-00001.jsonl"]):
        pytest.skip("BSC-LT/IFEval_es (pinned revision) is not in the local HF cache")
    with pytest.MonkeyPatch.context() as mp:
        import datasets.config
        import huggingface_hub.constants

        mp.setattr(datasets.config, "HF_HUB_OFFLINE", True)
        mp.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
        tasks = load_tasks("ifeval_es", revision=IFEVAL_ES_REVISION)
        rows = score_outputs(
            "ifeval_es",
            {f"ifeval-es-{k}": v for k, v in IFEVAL_ES_OUTPUTS.items()},
            key=lambda t, i, d: f"ifeval-es-{i}",
            revision=IFEVAL_ES_REVISION,
        )
    return tasks["ifeval_es"], rows


def test_real_ifeval_es_scores_equal_lm_eval_process_results(ifeval_es_task):
    from lm_eval.tasks.ifeval.multilingual.utils import process_results

    task, rows = ifeval_es_task
    assert len(task.eval_docs) == 541
    assert [r.doc_id for r in rows] == sorted(IFEVAL_ES_OUTPUTS)
    for row in rows:
        doc = task.eval_docs[row.doc_id]
        assert row.revision == IFEVAL_ES_REVISION and row.doc == doc
        assert row.response == IFEVAL_ES_OUTPUTS[row.doc_id]
        ids = doc["instruction_id_list"]
        assert all(i.startswith("es:") for i in ids)
        for metric in ("inst_level_strict_acc", "inst_level_loose_acc"):
            assert len(row.scores[f"{metric},none"]) == len(ids)
        direct = process_results(doc, [row.response])
        assert row.scores == {f"{k},none": v for k, v in direct.items()}
    got = {r.doc_id: r.scores["inst_level_strict_acc,none"] for r in rows}
    assert got == {1: [True], 14: [False], 18: [False], 33: [True, True, True]}


def test_real_ifeval_es_rows_can_drop_language_and_length_instructions(ifeval_es_task):
    _, rows = ifeval_es_task
    by_id = {r.doc_id: r for r in rows}
    drop = ("language", "length_constraints")
    assert ifeval_instructions(by_id[18], exclude_kinds=drop) == []
    assert ifeval_instructions(by_id[14], exclude_kinds=drop) == []
    assert [i for i, _, _ in ifeval_instructions(by_id[33], exclude_kinds=drop)] == [
        "es:keywords:letter_frequency",
        "es:detectable_format:number_highlighted_sections",
    ]
    assert ifeval_instructions(by_id[1], exclude_kinds=drop) == [
        ("es:punctuation:no_comma", True, True)
    ]


def test_real_ifeval_es_only_two_instructions_depend_on_the_random_state(ifeval_es_task):
    # lm-eval builds each checker from the doc kwargs, and build_description draws a random
    # default for a missing or unusable value: `letter_frequency` replaces a non a-z letter
    # ("#", "!") with a random letter. Those instructions are scored against a random letter
    # (the same in google/IFEval, keys 1122 and 1129), so their value depends on the global
    # random state, i.e. on which docs share the `simple_evaluate` call. Every other
    # instruction is fixed by its kwargs.
    import random

    from lm_eval.tasks.ifeval.multilingual.instructions_registry import INSTRUCTION_DICT

    task, _ = ifeval_es_task

    def args(doc, index, seed):
        random.seed(seed)
        iid = doc["instruction_id_list"][index]
        instruction = INSTRUCTION_DICT[iid](iid)
        instruction.build_description(**{k: v for k, v in doc["kwargs"][index].items() if v})
        got = instruction.get_instruction_args()
        if got and "prompt" in got:
            instruction.build_description(prompt=doc["prompt"])
            got = instruction.get_instruction_args()
        return got

    n, random_dependent = 0, []
    for doc in task.eval_docs:
        for index, iid in enumerate(doc["instruction_id_list"]):
            n += 1
            if args(doc, index, 1) != args(doc, index, 2):
                random_dependent.append((doc["key"], iid, doc["kwargs"][index]["letter"]))
    assert n > 541
    assert random_dependent == [
        (1122, "es:keywords:letter_frequency", "#"),
        (1129, "es:keywords:letter_frequency", "!"),
    ]
