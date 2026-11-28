"""Benchmark dataset builders on small hand-built fixtures (no network, no lm-eval load)."""

import json

import pytest

from dllm_planners.bench.spec import select_items
from dllm_planners.data import benchmarks as bm
from dllm_planners.data.io import read_dataset


def mgsm_docs(n=6):
    def docs(lang):
        prefix = "Pregunta" if lang == "es" else "Question"
        return [
            bm.Doc(f"mgsm_native_cot_{lang}", i, {"answer_number": i * 10}, f"{prefix}: q{i}")
            for i in range(n)
        ]

    return {lang: docs(lang) for lang in bm.LANGS}


def mgsm_bench(n=6, pilot=2, subs=None):
    return bm.Benchmark(
        name="mgsm-cot-0shot",
        items=tuple(bm.mgsm_items(mgsm_docs(n))),
        sources=("juletxara/mgsm",),
        subsamples=subs or {},
        pilot_pairs=pilot,
    )


def test_mgsm_item_fields():
    items = {i.id: i for i in bm.mgsm_items(mgsm_docs())}
    es = items["mgsm-es-0003"]
    assert es.lang == "es" and es.tags == ("es",) and es.pair == "mgsm-0003"
    assert (es.task, es.doc_id, es.answer, es.chat) == ("mgsm_native_cot_es", 3, "30", True)
    assert es.text == "Pregunta: q3"
    assert es.source == "juletxara/mgsm@b2f13d426afe3be8d69a7e739b36724db8b66bbc:es/test"
    assert items["mgsm-en-0003"].pair == "mgsm-0003"


def test_ifeval_pairs_by_key_not_row():
    rows = {
        "en": [{"key": 13, "prompt": "Write."}, {"key": 1000, "prompt": "Say."}],
        "es": [{"key": 1000, "prompt": "Di."}, {"key": 13, "prompt": "Escribe."}],
    }
    items = {i.id: i for i in bm.ifeval_items(rows)}
    assert items["ifeval-es-0013"].text == "Escribe." and items["ifeval-es-0013"].doc_id == 1
    assert items["ifeval-en-0013"].doc_id == 0 and items["ifeval-en-0013"].task == "ifeval"
    assert items["ifeval-es-1000"].task == "ifeval_es"
    assert bm.check_paired(items.values()) == ["ifeval-0013", "ifeval-1000"]


def test_mmlu_items_tag_and_answer():
    docs = {
        lang: [
            bm.Doc(
                f"mmlu_prox_lite_{lang}_math",
                0,
                {"question_id": 70, "answer": "G", "category": "math"},
                "x",
            )
        ]
        for lang in bm.LANGS
    }
    (en, es) = sorted(bm.mmlu_items(docs), key=lambda i: i.id)
    assert es.id == "mmluprox-es-0070" and es.tags == ("es", "math") and es.answer == "G"
    assert en.pair == es.pair == "mmluprox-0070"


def test_flores_lang_is_output_language():
    rows = {
        "en": [{"id": 0, "text": "Hello."}, {"id": 1, "text": "Bye."}],
        "es": [{"id": 1, "text": "Adiós."}, {"id": 0, "text": "Hola."}],
    }
    templates = {"es": "E: {{sentence_eng_Latn}}\nS:", "en": "S: {{sentence_spa_Latn}}\nE:"}

    def render(lang, doc):
        key = "sentence_eng_Latn" if lang == "es" else "sentence_spa_Latn"
        return templates[lang].split("{{")[0] + doc[key] + templates[lang].split("}}")[1]

    items = {i.id: i for i in bm.flores_items(rows, render)}
    es = items["flores-es-0000"]  # en -> es
    assert (es.text, es.reference, es.tags) == ("E: Hello.\nS:", "Hola.", ("es", "en-es"))
    en = items["flores-en-0001"]  # es -> en
    assert (en.text, en.reference, en.tags) == ("S: Adiós.\nE:", "Bye.", ("en", "es-en"))
    assert es.task is None and es.doc_id == 0 and es.license == "CC-BY-SA-4.0"


def test_flores_mismatched_ids_rejected():
    rows = {"en": [{"id": 0, "text": "a"}], "es": [{"id": 1, "text": "b"}]}
    with pytest.raises(ValueError, match="ids differ"):
        bm.flores_items(rows, lambda lang, doc: "x")


def test_check_paired_rejects_missing_twin():
    items = [i for i in bm.mgsm_items(mgsm_docs(3)) if i.id != "mgsm-en-0001"]
    with pytest.raises(ValueError, match="one item per language"):
        bm.check_paired(items)


def test_pair_order_is_seeded_and_deterministic():
    keys = [f"k{i}" for i in range(20)]
    assert bm.pair_order(keys, 1) == bm.pair_order(list(reversed(keys)), 1)
    assert bm.pair_order(keys, 1) != bm.pair_order(keys, 2)


def test_splits_are_paired_disjoint_and_nested():
    bench = mgsm_bench(n=10, pilot=3, subs={"-sub4": 4})
    files = bm.split_files(bench)
    pairs = {s: {i.pair for i in items} for s, items in files.items()}
    assert len(files[""]) == 20 and len(files["-pilot"]) == 6 and len(files["-main"]) == 14
    assert pairs["-pilot"].isdisjoint(pairs["-main"])
    assert pairs["-pilot"] | pairs["-main"] == pairs[""]
    assert pairs["-sub4"] <= pairs["-main"] and len(pairs["-sub4"]) == 4
    for items in files.values():
        bm.check_paired(items)
    order = bm.pair_order(sorted(pairs[""]), bench.seed)
    assert pairs["-pilot"] == set(order[:3]) and pairs["-sub4"] == set(order[3:7])


def test_subsample_too_large_rejected():
    with pytest.raises(ValueError, match="does not fit"):
        bm.split_files(mgsm_bench(n=4, pilot=2, subs={"-sub3": 3}))


def test_two_conditions_get_the_same_split_pairs():
    a = mgsm_bench(n=10, pilot=3, subs={"-sub4": 4})
    docs8 = {
        lang: [bm.Doc(d.task, d.doc_id, d.doc, "8shot " + d.text) for d in ds]
        for lang, ds in mgsm_docs(10).items()
    }
    b = bm.Benchmark(
        name="mgsm-cot-8shot",
        items=tuple(bm.mgsm_items(docs8)),
        sources=a.sources,
        subsamples=a.subsamples,
        pilot_pairs=3,
    )
    assert bm.split_pairs(a) == bm.split_pairs(b)


def test_written_file_is_canonical_and_reads_back(tmp_path):
    bench = mgsm_bench(n=6, pilot=2)
    meta = bm.write_benchmark(bench, tmp_path)
    assert set(meta["files"]) == {
        "mgsm-cot-0shot-v1.jsonl",
        "mgsm-cot-0shot-v1-pilot.jsonl",
        "mgsm-cot-0shot-v1-main.jsonl",
    }
    for name, info in meta["files"].items():
        path = tmp_path / name
        items, sha = read_dataset(path)
        assert sha == info["sha256"] == bm.sha256_bytes(path.read_bytes())
        assert info["n_items"] == len(items) == 2 * info["n_pairs"]
    assert meta["split"]["seed"] == bm.SPLIT_SEED
    assert meta["sources"]["juletxara/mgsm"]["license"] == "CC-BY-SA-4.0"
    assert meta["prompt"] == bm.PROMPTS["mgsm-cot-0shot"]
    json.dumps(meta)  # serializable


def test_rebuild_is_byte_identical(tmp_path):
    m1 = bm.write_benchmark(mgsm_bench(), tmp_path / "a")
    m2 = bm.write_benchmark(mgsm_bench(), tmp_path / "b")
    assert m1 == m2


@pytest.mark.parametrize("limit", [2, 4, 6, 10])
def test_even_limit_keeps_aligned_pairs(limit):
    items = bm.mgsm_items(mgsm_docs(8))
    chosen = select_items(items, limit)
    assert len(chosen) == limit
    assert bm.check_paired(chosen)  # every chosen pair has its es and en item
    assert {i.pair for i in chosen} == {f"mgsm-{n:04d}" for n in range(limit // 2)}


def test_odd_limit_leaves_one_english_item_unpaired():
    chosen = select_items(bm.mgsm_items(mgsm_docs(8)), 3)
    assert sorted(i.id for i in chosen) == ["mgsm-en-0000", "mgsm-en-0001", "mgsm-es-0000"]


class FakeSplit:
    def __init__(self, files):
        self.cache_files = [{"filename": f} for f in files]


def test_verify_revision_accepts_pinned_cache_files():
    rev = "b2f13d426afe3be8d69a7e739b36724db8b66bbc"
    ds = {"test": FakeSplit([f"/c/datasets/juletxara___mgsm/es/0.0.0/{rev}/mgsm-test.arrow"])}
    bm.verify_revision("mgsm_native_cot_es", ds, rev)


@pytest.mark.parametrize(
    "files", [["/c/datasets/juletxara___mgsm/es/0.0.0/" + "0" * 40 + "/t.arrow"], []]
)
def test_verify_revision_rejects_other_or_unknown_revision(files):
    with pytest.raises(RuntimeError, match="not from revision"):
        bm.verify_revision(
            "t", {"test": FakeSplit(files)}, "b2f13d426afe3be8d69a7e739b36724db8b66bbc"
        )


def test_gated_download_failure_names_the_repo(monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    def refuse(*args, **kwargs):
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    with pytest.raises(bm.GatedAccessError, match="openlanguagedata/flores_plus") as err:
        bm.hf_file("openlanguagedata/flores_plus", "devtest/eng_Latn.jsonl")
    assert "huggingface.co/datasets/openlanguagedata/flores_plus" in str(err.value)


def test_non_gated_download_failure_is_not_rewritten(monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    def refuse(*args, **kwargs):
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    with pytest.raises(LocalEntryNotFoundError):
        bm.hf_file("google/IFEval", "ifeval_input_data.jsonl")


def test_ifeval_metadata_records_the_ifeval_es_scoring_differences():
    assert "ifeval_es" in bm.PROMPTS["ifeval"]
    assert not any("UNSUPPORTED_TASKS" in d for d in bm.DEVIATIONS["ifeval"])
    assert any("spaCy" in d and "es:" in d for d in bm.DEVIATIONS["ifeval"])
    assert any("1122" in d and "1129" in d for d in bm.DEVIATIONS["ifeval"])


def _mgsm11_docs(n):
    return {
        lang: [
            bm.Doc(f"mgsm_native_cot_{lang}", i, {"answer_number": i}, f"{lang}{i}")
            for i in range(n)
        ]
        for lang in bm.MGSM11_LANGS
    }


def test_mgsm11_langs_and_items_for_every_language():
    assert bm.MGSM11_LANGS == ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")
    assert bm.LANGS == ("en", "es")  # IFEval and FLORES keep the pair
    items = bm.mgsm_items(_mgsm11_docs(3), bm.MGSM11_LANGS)
    assert len(items) == 33
    assert bm.check_paired(items, bm.MGSM11_LANGS) == ["mgsm-0000", "mgsm-0001", "mgsm-0002"]
    with pytest.raises(ValueError, match="exactly one item per language"):
        bm.check_paired(items)  # the default en/es pair rejects 11 languages
    assert {i.id for i in items if i.lang == "bn"} == {f"mgsm-bn-{n:04d}" for n in range(3)}


def test_mgsm11_split_and_counts_use_the_language_tuple(tmp_path):
    bench = bm.Benchmark(
        name="mgsm11-cot-0shot",
        items=tuple(bm.mgsm_items(_mgsm11_docs(6), bm.MGSM11_LANGS)),
        sources=("juletxara/mgsm",),
        pilot_pairs=2,
        langs=bm.MGSM11_LANGS,
    )
    files = bm.split_files(bench)
    assert len(files["-pilot"]) == 22 and len(files["-main"]) == 44
    meta = bm.write_benchmark(bench, tmp_path)
    assert meta["files"]["mgsm11-cot-0shot-v1.jsonl"]["n_pairs"] == 6
    assert "mgsm11-cot-0shot" in bm.BUILDERS
