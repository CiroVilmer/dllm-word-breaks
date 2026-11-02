"""Per-item scores from lm-eval 0.4.13 task definitions over stored outputs (the replay model).

The toy task is MGSM-es's generation config, filters and metric on a local JSON file, so it runs
offline. The real `mgsm_native_cot_es` test needs the pinned dataset files in the HF cache and
skips otherwise (like the tokenizer-cached tests); it may still contact the Hub to resolve the
revision."""

import json

import pytest

pytest.importorskip("lm_eval")

from dllm_planners.scoring.lm_eval_replay import score_outputs  # noqa: E402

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
]

OUTPUTS = {
    "toy-0": "9 * 2 = 18 dólares. La respuesta es 18.",
    "toy-1": "2 + 1, en total 3",
    "toy-2": "La respuesta es 5000.\n\nPregunta: otra. La respuesta es 70000.",
}


def _key(task, doc_id, doc):
    return f"toy-{doc_id}"


@pytest.fixture
def toy_task(tmp_path):
    path = tmp_path / "toy.jsonl"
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


def test_per_item_scores_on_a_subset_keep_the_original_doc_ids(toy_task):
    rows = score_outputs(toy_task, OUTPUTS, key=_key)
    by_id = {r.item_id: r for r in rows}
    assert sorted(by_id) == ["toy-0", "toy-1", "toy-2"]  # toy-3 has no output: not scored
    assert [by_id[i].doc_id for i in ("toy-0", "toy-1", "toy-2")] == [0, 1, 2]
    assert all(r.task == "toy_mgsm_es" for r in rows)

    assert by_id["toy-0"].scores == {
        "exact_match,strict-match": 1.0,
        "exact_match,flexible-extract": 1.0,
    }
    # number only at the end: strict fails, flexible (last number) passes
    assert by_id["toy-1"].scores["exact_match,strict-match"] == 0.0
    assert by_id["toy-1"].extracted["strict-match"] == "[invalid]"
    assert by_id["toy-1"].scores["exact_match,flexible-extract"] == 1.0
    # without lm-eval's `until`, the last number comes from the invented next question
    assert by_id["toy-2"].scores["exact_match,flexible-extract"] == 1.0
    assert by_id["toy-2"].stop_cut == "Pregunta:"
    assert by_id["toy-2"].response == OUTPUTS["toy-2"]


def test_apply_until_cuts_like_lm_eval_generation_would(toy_task):
    from langdetect import DetectorFactory

    DetectorFactory.seed = None
    rows = score_outputs(toy_task, OUTPUTS, key=_key, apply_until=True)
    assert DetectorFactory.seed == 0  # IFEval's language checks use langdetect: seeded
    json.dumps([r.scores for r in rows])  # per-item rows serialise as-is
    by_id = {r.item_id: r for r in rows}
    assert by_id["toy-2"].response == "La respuesta es 5000.\n\n"
    assert by_id["toy-2"].scores["exact_match,flexible-extract"] == 0.0
    assert by_id["toy-0"].stop_cut is None
    assert by_id["toy-0"].scores["exact_match,flexible-extract"] == 1.0


def test_a_non_prefix_subset_is_scored_against_its_own_docs(toy_task):
    outputs = {"toy-3": "La respuesta es 7.", "toy-1": "La respuesta es 4."}
    rows = score_outputs(toy_task, outputs, key=_key)
    assert [(r.item_id, r.doc_id) for r in rows] == [("toy-1", 1), ("toy-3", 3)]
    assert [r.scores["exact_match,strict-match"] for r in rows] == [0.0, 1.0]
    assert [r.doc for r in rows] == [DOCS[1], DOCS[3]]


def test_unknown_item_ids_are_an_error(toy_task):
    with pytest.raises(ValueError, match="toy-9"):
        score_outputs(toy_task, {**OUTPUTS, "toy-9": "x"}, key=_key)


def test_two_docs_with_the_same_key_are_an_error(toy_task):
    with pytest.raises(ValueError, match="same item id"):
        score_outputs(toy_task, OUTPUTS, key=lambda task, doc_id, doc: "toy-0")


MGSM_REVISION = "b2f13d426afe3be8d69a7e739b36724db8b66bbc"


def _mgsm_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    files = ["es/test-00000-of-00001.parquet", "es/train-00000-of-00001.parquet"]
    return all(
        isinstance(
            try_to_load_from_cache(
                "juletxara/mgsm", f, revision=MGSM_REVISION, repo_type="dataset"
            ),
            str,
        )
        for f in files
    )


def test_real_mgsm_native_cot_es_pinned():
    if not _mgsm_cached():
        pytest.skip("juletxara/mgsm (pinned revision) is not in the local HF cache")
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
    assert [(r.item_id, r.doc_id, r.doc["answer_number"]) for r in rows] == [
        ("mgsm-es-001", 1, 3),
        ("mgsm-es-002", 2, 70000),
        ("mgsm-es-004", 4, 20),
    ]
    scores = {r.item_id: r.scores for r in rows}
    assert scores == {
        "mgsm-es-001": {"exact_match,strict-match": 0.0, "exact_match,flexible-extract": 1.0},
        "mgsm-es-002": {"exact_match,strict-match": 0.0, "exact_match,flexible-extract": 0.0},
        "mgsm-es-004": {"exact_match,strict-match": 1.0, "exact_match,flexible-extract": 1.0},
    }
