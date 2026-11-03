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
