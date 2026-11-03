"""Routing of `scoring.quality.score_cell` with the replay mocked: registered tasks grouped into one
call per dataset revision, the doc key, IFEval_es scored like IFEval (with the counts without
`language:*` / `length_constraints:*`), a task the replay refuses reported as `unsupported` (null,
never 0), items without a scorer, mixed revisions refused. The real replay runs in
`tests/integration/test_items_e2e.py` (inline toy tasks) and `test_quality_cell_real.py`."""

from types import SimpleNamespace

import pytest

pytest.importorskip("lm_eval")

from dllm_planners.data.schema import DatasetItem
from dllm_planners.scoring import quality
from dllm_planners.scoring.quality import score_cell, source_revision
from tests.support.word_traces import make_manifest, make_result, toks

REV_A = "a" * 40
REV_B = "b" * 40


def item(item_id, lang, task, doc_id, rev=REV_A, **extra):
    return DatasetItem(
        id=item_id,
        lang=lang,
        text="t",
        source=f"repo@{rev}:{lang}/test",
        license="x",
        author="x",
        task=task,
        doc_id=doc_id,
        **extra,
    )


def sample(item_id):
    return make_result(toks("La", "respuesta", "es", "(A)"), sample_id=item_id), make_manifest()


class FakeReplay:
    """Stands in for `lm_eval_replay.score_results`: records each call, scores every doc 1."""

    def __init__(self, scores=None):
        self.calls = []
        self.scores = scores or {"exact_match,custom-extract": 1.0}
        self.docs = {}  # sample id -> lm-eval doc (IFEval: instruction_id_list)

    def __call__(self, tasks, samples, *, key, revision, task_manager=None):
        samples = list(samples)
        self.calls.append((tasks, revision, sorted(r["sample_id"] for r, _ in samples), key))
        rows = []
        for result, _ in samples:
            task, doc_id = self.where[result["sample_id"]]
            assert key(task, doc_id, {}) == result["sample_id"]
            rows.append(
                SimpleNamespace(
                    item_id=result["sample_id"],
                    task=task,
                    revision=revision,
                    scores=dict(self.scores),
                    extracted={"custom-extract": "A"},
                    stop_cut=None,
                    doc=self.docs.get(result["sample_id"], {}),
                )
            )
        return rows


@pytest.fixture
def replay(monkeypatch):
    fake = FakeReplay()
    monkeypatch.setattr("dllm_planners.scoring.lm_eval_replay.score_results", fake)
    return fake


def test_registered_tasks_share_one_call_per_revision(replay):
    items = {
        i.id: i
        for i in (
            item("mmluprox-es-0001", "es", "mmlu_prox_lite_es_math", 3),
            item("mmluprox-es-0002", "es", "mmlu_prox_lite_es_law", 5),
            item("mmluprox-en-0001", "en", "mmlu_prox_lite_en_math", 3),
            item("mmluprox-en-0003", "en", "mmlu_prox_lite_en_law", 0),  # no sample
        )
    }
    replay.where = {i.id: (i.task, i.doc_id) for i in items.values()}
    scored = ["mmluprox-es-0001", "mmluprox-es-0002", "mmluprox-en-0001"]
    out = score_cell(items, [sample(s) for s in scored], "mmluprox")
    assert len(replay.calls) == 1
    tasks, revision, ids, key = replay.calls[0]
    assert sorted(tasks) == [
        "mmlu_prox_lite_en_math",
        "mmlu_prox_lite_es_law",
        "mmlu_prox_lite_es_math",
    ]
    assert revision == REV_A and len(ids) == 3
    # docs of the task outside the dataset get a unique placeholder; dataset docs their item id
    assert key("mmlu_prox_lite_es_math", 7, {}) == "_unused:mmlu_prox_lite_es_math:7"
    assert key("mmlu_prox_lite_es_law", 5, {}) == "mmluprox-es-0002"
    assert "mmlu_prox_lite_en_law" not in tasks  # its only item has no sample: not loaded
    row = out["mmluprox-es-0002"]
    assert (row.status, row.metric, row.primary) == ("scored", "exact_match,custom-extract", 1.0)
    assert row.secondary is None and row.metric_secondary is None  # symmetric regex: not built
    assert row.extracted == "A" and row.extraction_failed is False
    assert row.scorer == "lm-eval@0.4.13:mmlu_prox_lite_es_law"


def test_two_revisions_give_two_calls_and_a_mixed_task_is_refused(replay):
    items = {
        i.id: i
        for i in (
            item("mgsm-es-0001", "es", "mgsm_native_cot_es", 1, REV_A),
            item("mgsm-en-0001", "en", "mgsm_native_cot_en", 1, REV_B),
        )
    }
    replay.where = {i.id: (i.task, i.doc_id) for i in items.values()}
    replay.scores = {"exact_match,flexible-extract": 0.0, "exact_match,strict-match": 0.0}
    score_cell(items, [sample(s) for s in items], "mgsm")
    assert sorted(c[1] for c in replay.calls) == [REV_A, REV_B]
    mixed = {
        **items,
        "mgsm-es-0002": item("mgsm-es-0002", "es", "mgsm_native_cot_es", 2, REV_B),
    }
    replay.where["mgsm-es-0002"] = ("mgsm_native_cot_es", 2)
    with pytest.raises(ValueError, match="single dataset revision"):
        score_cell(mixed, [sample(s) for s in mixed], "mgsm")


IFEVAL_SCORES = {
    "prompt_level_strict_acc,none": False,
    "inst_level_strict_acc,none": [True, False, True],
    "prompt_level_loose_acc,none": True,
    "inst_level_loose_acc,none": [True, True, True],
}


def test_ifeval_and_ifeval_es_are_scored_with_the_sensitivity_counts(replay):
    items = {
        i.id: i
        for i in (
            item("ifeval-es-0001", "es", "ifeval_es", 0),
            item("ifeval-en-0001", "en", "ifeval", 0),
        )
    }
    replay.where = {i.id: (i.task, i.doc_id) for i in items.values()}
    replay.scores = IFEVAL_SCORES
    replay.docs = {
        # IFEval_es ids carry an `es:` prefix; the kind is read without it
        "ifeval-es-0001": {
            "instruction_id_list": [
                "es:language:response_language",
                "es:punctuation:no_comma",
                "es:length_constraints:number_words",
            ]
        },
        "ifeval-en-0001": {
            "instruction_id_list": [
                "punctuation:no_comma",
                "detectable_format:title",
                "change_case:english_lowercase",
            ]
        },
    }
    out = score_cell(items, [sample(s) for s in items], "ifeval")
    assert [sorted(c[0]) for c in replay.calls] == [["ifeval", "ifeval_es"]]  # one revision
    for row in out.values():
        assert row.status == "scored"
        assert (row.primary, row.secondary) == (0.0, 1.0)
        assert (row.inst_n, row.inst_strict_followed, row.inst_loose_followed) == (3, 2, 3)
        assert row.extraction_failed is None  # IFEval extracts nothing
    es, en = out["ifeval-es-0001"], out["ifeval-en-0001"]
    assert (es.has_language_instr, es.has_length_instr) == (True, True)
    # only punctuation:no_comma is left; it is the instruction strict scored False
    assert (es.core_inst_n, es.core_inst_strict_followed, es.core_inst_loose_followed) == (1, 0, 1)
    assert (es.core_prompt_strict, es.core_prompt_loose) == (0.0, 1.0)
    assert (en.has_language_instr, en.has_length_instr) == (False, False)
    assert (en.core_inst_n, en.core_inst_strict_followed) == (3, 2)
    assert en.core_prompt_strict == 0.0


def test_a_task_the_replay_refuses_is_unsupported_with_null_quality(replay, monkeypatch):
    monkeypatch.setattr(
        "dllm_planners.scoring.lm_eval_replay.UNSUPPORTED_TASKS",
        {"dummy_task": "dummy is out of scope (test)"},
    )
    items = {
        i.id: i
        for i in (
            item("ifeval-es-0001", "es", "dummy_task", 0),
            item("ifeval-en-0001", "en", "ifeval", 0),
        )
    }
    replay.where = {i.id: (i.task, i.doc_id) for i in items.values()}
    replay.scores = IFEVAL_SCORES
    replay.docs = {"ifeval-en-0001": {"instruction_id_list": ["a:b", "c:d", "e:f"]}}
    out = score_cell(items, [sample(s) for s in items], "ifeval")
    refused = out["ifeval-es-0001"]
    assert refused.status == "unsupported" and refused.primary is None
    assert refused.inst_n is None and "dummy is out of scope" in refused.note
    assert out["ifeval-en-0001"].status == "scored"
    assert [c[0] for c in replay.calls] == [["ifeval"]]  # the refused task is never loaded


def test_items_without_scorer_unknown_samples_and_duplicate_docs(replay):
    plain = DatasetItem(id="x-es-0001", lang="es", text="t", source="s", license="x", author="x")
    out = score_cell({plain.id: plain}, [sample(plain.id)], "mgsm")
    assert out[plain.id].status == "no_scorer" and out[plain.id].primary is None
    assert replay.calls == []
    with pytest.raises(KeyError, match="not an item"):
        score_cell({}, [sample("mgsm-es-0009")], "mgsm")
    a = item("mgsm-es-0001", "es", "mgsm_native_cot_es", 1)
    b = item("mgsm-es-0002", "es", "mgsm_native_cot_es", 1)
    replay.where = {a.id: (a.task, 1), b.id: (b.task, 1)}
    with pytest.raises(ValueError, match="both mgsm_native_cot_es doc 1"):
        score_cell({a.id: a, b.id: b}, [sample(a.id)], "mgsm")


def test_source_revision():
    assert source_revision(item("m-es-1", "es", "t", 0)) == REV_A
    assert quality.source_revision(DatasetItem(**{**_plain(), "source": "repo:es"})) is None


def _plain():
    return dict(id="m-es-0001", lang="es", text="t", source="s", license="x", author="x")
