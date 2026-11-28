"""The committed benchmark datasets: their metadata, pairing and splits (offline), and their text
against lm-eval's own render (skipped when the pinned dataset files are not in the HF cache)."""

import json
import re
from pathlib import Path

import pytest

from dllm_planners.bench.spec import select_items
from dllm_planners.data import benchmarks as bm
from dllm_planners.data.io import read_dataset

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
SUBSAMPLES = {
    "mgsm-cot-0shot": {"-sub100"},
    "mgsm-cot-8shot": {"-sub100"},
    "mgsm11-cot-0shot": set(),
    "mmluprox-lite-cot-0shot": {"-sub300"},
    "ifeval": set(),
    "flores-plus-devtest": set(),
}
SIZES = {
    "mgsm-cot-0shot": 250,
    "mgsm-cot-8shot": 250,
    "mgsm11-cot-0shot": 250,
    "ifeval": 541,
    "mmluprox-lite-cot-0shot": 588,
    "flores-plus-devtest": 1012,
}


def meta(name):
    return json.loads((DATASETS / f"{name}-v1.meta.json").read_text(encoding="utf-8"))


def load(name, suffix=""):
    folder = DATASETS / "gated" if meta(name)["gated"] else DATASETS
    path = folder / bm.file_name(name, suffix)
    if not path.is_file():
        pytest.skip(f"{path.name} not built here (gated: rebuild with scripts/build_benchmarks.py)")
    return read_dataset(path)


@pytest.mark.parametrize("name", list(bm.BUILDERS))
def test_files_match_metadata_and_are_paired(name):
    m = meta(name)
    assert m["split"]["seed"] == bm.SPLIT_SEED and m["split"]["pilot_pairs"] == bm.PILOT_PAIRS
    expected = {"", "-pilot", "-main", *SUBSAMPLES[name]}
    assert set(m["files"]) == {bm.file_name(name, s) for s in expected}
    pairs = {}
    for suffix in expected:
        items, sha = load(name, suffix)
        info = m["files"][bm.file_name(name, suffix)]
        assert sha == info["sha256"] and len(items) == info["n_items"]
        pairs[suffix] = set(
            bm.check_paired(items, bm.MGSM11_LANGS if name == "mgsm11-cot-0shot" else bm.LANGS)
        )
    assert len(pairs[""]) == SIZES[name]
    assert len(pairs["-pilot"]) == bm.PILOT_PAIRS
    assert pairs["-pilot"].isdisjoint(pairs["-main"])
    assert pairs["-pilot"] | pairs["-main"] == pairs[""]
    for sub in SUBSAMPLES[name]:
        assert pairs[sub] <= pairs["-main"]
        assert len(pairs[sub]) == int(sub.removeprefix("-sub"))
        assert sorted(pairs[sub]) == m["split"]["pairs"][sub]


def test_gated_text_is_not_committed():
    assert meta("flores-plus-devtest")["gated"] is True
    assert not list(DATASETS.glob("flores*.jsonl"))
    assert "/datasets/gated/" in (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_mgsm_conditions_share_ids_answers_and_splits():
    zero, _ = load("mgsm-cot-0shot")
    eight, _ = load("mgsm-cot-8shot")
    assert [(i.id, i.pair, i.answer, i.doc_id) for i in zero] == [
        (i.id, i.pair, i.answer, i.doc_id) for i in eight
    ]
    assert meta("mgsm-cot-0shot")["split"]["pairs"] == meta("mgsm-cot-8shot")["split"]["pairs"]


@pytest.mark.parametrize("name", ["mgsm-cot-0shot", "ifeval", "mmluprox-lite-cot-0shot"])
def test_limit_on_a_committed_file_keeps_pairs(name):
    items, _ = load(name)
    chosen = select_items(items, 20)
    assert len(bm.check_paired(chosen)) == 10


def test_mgsm_8shot_exemplar_order_is_the_same_in_both_languages():
    """Per test doc, the 8 exemplars' answers come in the same order in es and en (each task has
    its own few-shot RNG with the same seed, and the train exemplars are parallel)."""
    items, _ = load("mgsm-cot-8shot")
    by_id = {i.id: i for i in items}
    for n in range(250):
        es = re.findall(r"La respuesta es (-?[\d.,]+)\.", by_id[f"mgsm-es-{n:04d}"].text)
        en = re.findall(r"The answer is (-?[\d.,]+)\.", by_id[f"mgsm-en-{n:04d}"].text)
        assert len(es) == 8 and es == en, n


# ---------------------------------------------------------------- against lm-eval (HF cache)


def cached(repo, filename):
    from huggingface_hub import try_to_load_from_cache

    hit = try_to_load_from_cache(repo, filename, revision=bm.REVISIONS[repo], repo_type="dataset")
    return isinstance(hit, str)


needs_mgsm = pytest.mark.skipif(
    not all(cached("juletxara/mgsm", f"{lang}/test-00000-of-00001.parquet") for lang in bm.LANGS),
    reason="MGSM not in the HF cache",
)
needs_mmlu = pytest.mark.skipif(
    not cached("li-lab/MMLU-ProX-Lite", "es/test-00000-of-00001.parquet"),
    reason="MMLU-ProX-Lite not in the HF cache",
)
needs_ifeval = pytest.mark.skipif(
    not cached("google/IFEval", "ifeval_input_data.jsonl"), reason="IFEval not in the HF cache"
)


def requests_render(task_names, revision, shots):
    """An independent route to lm-eval's contexts: build_all_requests on fresh task objects."""
    from dllm_planners.scoring.lm_eval_replay import load_tasks

    tasks = load_tasks(task_names, revision=revision)
    out = {}
    for name in task_names:
        task = tasks[name]
        task.set_config(key="num_fewshot", value=shots)
        task.set_fewshot_seed(seed=bm.LM_EVAL_FEWSHOT_SEED)
        task.build_all_requests(rank=0, world_size=1)
        out[name] = {inst.doc_id: inst.arguments[0] for inst in task.instances}
    return out


@needs_mgsm
@pytest.mark.parametrize("shots", [0, 8])
def test_mgsm_text_equals_lm_eval_render(shots):
    items, _ = load(f"mgsm-cot-{shots}shot")
    names = [f"mgsm_native_cot_{lang}" for lang in bm.LANGS]
    render = requests_render(names, bm.REVISIONS["juletxara/mgsm"], shots)
    for item in items:  # all 250 per language: the 8-shot order depends on the full pass
        assert item.text == render[item.task][item.doc_id], item.id


@needs_mmlu
def test_mmlu_text_equals_lm_eval_render():
    """All 28 leaf tasks (14 subjects x es/en), every item."""
    items, _ = load("mmluprox-lite-cot-0shot")
    names = [f"mmlu_prox_lite_{lang}_{s}" for lang in bm.LANGS for s in bm.MMLU_SUBJECTS]
    render = requests_render(names, bm.REVISIONS["li-lab/MMLU-ProX-Lite"], 0)
    for item in items:
        assert item.text == render[item.task][item.doc_id], item.id
    assert sum(len(r) for r in render.values()) == len(items) == 1176


@needs_ifeval
def test_ifeval_en_text_and_doc_ids_equal_lm_eval():
    from dllm_planners.scoring.lm_eval_replay import load_tasks

    task = load_tasks(["ifeval"], revision=bm.REVISIONS["google/IFEval"])["ifeval"]
    items, _ = load("ifeval")
    docs = task.eval_docs
    for item in (i for i in items if i.lang == "en"):
        doc = docs[item.doc_id]
        assert item.id == f"ifeval-en-{doc['key']:04d}"
        assert item.text == task.doc_to_text(doc)


needs_ifeval_es = pytest.mark.skipif(
    not cached("BSC-LT/IFEval_es", "data/test-00000-of-00001.jsonl"),
    reason="IFEval_es not in the HF cache",
)


@needs_ifeval_es
def test_ifeval_es_doc_ids_follow_lm_eval_doc_order():
    """lm-eval's ifeval_es has no process_docs, so its docs are `load_dataset(...)["test"]` in
    order (the task is loaded and scored in test_score_lm_eval.py; here only the raw files)."""
    import datasets

    repo = "BSC-LT/IFEval_es"
    docs = datasets.load_dataset(repo, revision=bm.REVISIONS[repo], split="test")
    bm.verify_revision("ifeval_es", {"test": docs}, bm.REVISIONS[repo])
    items, _ = load("ifeval")
    for item in (i for i in items if i.lang == "es"):
        doc = docs[item.doc_id]
        assert item.id == f"ifeval-es-{doc['key']:04d}" and item.text == doc["prompt"]


def test_a_spec_on_a_new_dataset_expands(tmp_path):
    from dllm_planners.bench.spec import expand, load_spec

    spec_path = tmp_path / "s.yaml"
    spec_path.write_text(
        "name: benchdata-test\n"
        f"dataset: {(DATASETS / 'mgsm-cot-8shot-v1-sub100.jsonl').as_posix()}\n"
        "max_new_tokens: 512\nseeds: [0]\n"
        "cells:\n  - model: dream-7b-instruct\n    rate: {kind: steps_fraction, values: [2]}\n",
        encoding="utf-8",
    )
    spec = load_spec(spec_path)
    assert (
        len(spec.items) == 200
        and spec.dataset_sha
        == meta("mgsm-cot-8shot")["files"]["mgsm-cot-8shot-v1-sub100.jsonl"]["sha256"]
    )
    assert len(expand(spec)) == 1


# ---------------------------------------------------------------- mgsm11 (experiment B)


def test_mgsm11_has_every_language_for_every_pair():
    items, _ = load("mgsm11-cot-0shot")
    assert len(items) == 250 * 11
    assert len(bm.check_paired(items, bm.MGSM11_LANGS)) == 250
    assert {i.lang for i in items} == set(bm.MGSM11_LANGS)
    assert all(i.task == f"mgsm_native_cot_{i.lang}" and i.tags == (i.lang,) for i in items)


def test_mgsm11_main_pairs_equal_mgsm_main_pairs():
    items, _ = load("mgsm11-cot-0shot", "-main")
    old, _ = load("mgsm-cot-0shot", "-main")
    assert {i.pair for i in items} == {i.pair for i in old}
    assert len({i.pair for i in items}) == 200
    assert len(bm.check_paired(items, bm.MGSM11_LANGS)) == 200


def test_mgsm11_es_en_text_identical_to_mgsm():
    new, _ = load("mgsm11-cot-0shot")
    old, _ = load("mgsm-cot-0shot")
    by_id = {i.id: i for i in new}
    for i in old:
        assert by_id[i.id] == i, i.id


def test_existing_dataset_hashes_unchanged():
    """Every committed old file still hashes to the sha256 its metadata recorded."""
    for name in ("mgsm-cot-0shot", "mgsm-cot-8shot", "ifeval", "mmluprox-lite-cot-0shot"):
        for fname, info in meta(name)["files"].items():
            assert bm.sha256_bytes((DATASETS / fname).read_bytes()) == info["sha256"], fname
