"""`scoring.quality.score_cell` through the real replay on the pinned MMLU-ProX-Lite es files: the
registered-task path that `bench.py rows` takes (revision read from `DatasetItem.source`, several
leaf tasks in one call, the primary key `exact_match,custom-extract`). Skips when the files are
not in the HF cache; the Hub is forced offline."""

import pytest

pytest.importorskip("lm_eval")

from dllm_planners.data.benchmarks import REVISIONS  # noqa: E402
from dllm_planners.data.schema import DatasetItem  # noqa: E402
from dllm_planners.scoring.lm_eval_replay import load_tasks  # noqa: E402
from dllm_planners.scoring.quality import score_cell  # noqa: E402
from tests.integration.test_score_lm_eval import _cached, hub_offline  # noqa: E402, F401
from tests.support.word_traces import make_manifest, make_result, toks  # noqa: E402

REPO = "li-lab/MMLU-ProX-Lite"
REV = REVISIONS[REPO]


def test_mmlu_prox_lite_es_cell(hub_offline):  # noqa: F811
    files = ["es/test-00000-of-00001.parquet", "es/validation-00000-of-00001.parquet"]
    if not _cached(REPO, REV, files):
        pytest.skip("li-lab/MMLU-ProX-Lite (pinned revision) is not in the local HF cache")
    names = ["mmlu_prox_lite_es_math", "mmlu_prox_lite_es_biology"]
    tasks = load_tasks(names, revision=REV)
    items, samples, expected = {}, [], {}
    for name, doc_id, right in (
        ("mmlu_prox_lite_es_math", 3, True),
        ("mmlu_prox_lite_es_biology", 0, False),
    ):
        doc = tasks[name].eval_docs[doc_id]
        item_id = f"mmluprox-es-{int(doc['question_id']):04d}"
        items[item_id] = DatasetItem(
            id=item_id,
            lang="es",
            text="t",
            source=f"{REPO}@{REV}:es/test",
            license="MIT",
            author="test",
            pair=f"mmluprox-{int(doc['question_id']):04d}",
            task=name,
            doc_id=doc_id,
        )
        letter = doc["answer"] if right else ("A" if doc["answer"] != "A" else "B")
        samples.append(
            (
                make_result(
                    toks("Pensemos.", "La", "respuesta", "es", f"({letter})"), sample_id=item_id
                ),
                make_manifest(),
            )
        )
        expected[item_id] = 1.0 if right else 0.0
    out = score_cell(items, samples, "mmluprox")
    assert {k: v.primary for k, v in out.items()} == expected
    assert all(v.revision == REV and v.extraction_failed is False for v in out.values())
    assert all(v.metric == "exact_match,custom-extract" for v in out.values())


def test_ifeval_and_ifeval_es_pilot_items_get_real_quality(hub_offline):  # noqa: F811
    """IFEval_es is scorable since PR #17: its rows carry real values, not `unsupported`."""
    import importlib.util

    from dllm_planners.data.io import read_dataset
    from dllm_planners.models.registry import ROOT
    from dllm_planners.scoring.lm_eval_replay import instruction_kind
    from tests.integration.test_score_lm_eval import IFEVAL_ES_MODULES

    missing = [m for m in IFEVAL_ES_MODULES if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(f"IFEval_es needs {missing}")
    if not _cached("google/IFEval", REVISIONS["google/IFEval"], ["ifeval_input_data.jsonl"]):
        pytest.skip("google/IFEval (pinned revision) is not in the local HF cache")
    es_file = ["data/test-00000-of-00001.jsonl"]
    if not _cached("BSC-LT/IFEval_es", REVISIONS["BSC-LT/IFEval_es"], es_file):
        pytest.skip("BSC-LT/IFEval_es (pinned revision) is not in the local HF cache")
    items, _ = read_dataset(ROOT / "datasets" / "ifeval-v1-pilot.jsonl")
    items = {i.id: i for i in items}
    picked = [i for i in sorted(items) if i.startswith("ifeval-es-")][:2]
    picked += [i for i in sorted(items) if i.startswith("ifeval-en-")][:2]
    words = ("Hola,", "mundo.", "Respuesta", "corta.")
    samples = [(make_result(toks(*words), sample_id=i), make_manifest()) for i in picked]
    out = score_cell(items, samples, "ifeval")
    tasks = load_tasks(["ifeval"], revision=REVISIONS["google/IFEval"])
    for item_id in picked:
        q = out[item_id]
        assert q.status == "scored", (item_id, q.note)
        assert q.primary in (0.0, 1.0) and q.secondary in (0.0, 1.0)
        assert q.inst_n >= 1 and 0 <= q.inst_strict_followed <= q.inst_n
        assert 0 <= q.core_inst_n <= q.inst_n
        assert isinstance(q.has_language_instr, bool) and isinstance(q.has_length_instr, bool)
        if items[item_id].lang == "en":
            doc = tasks["ifeval"].eval_docs[items[item_id].doc_id]
            kinds = [instruction_kind(i) for i in doc["instruction_id_list"]]
            assert q.inst_n == len(kinds)
            assert q.core_inst_n == sum(k not in ("language", "length_constraints") for k in kinds)
    assert {out[i].scorer for i in picked} == {
        "lm-eval@0.4.13:ifeval_es",
        "lm-eval@0.4.13:ifeval",
    }
