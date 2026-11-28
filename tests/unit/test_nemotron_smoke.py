"""Pure pieces of the Nemotron smoke (`analysis/nemotron_smoke.py`): the decision rule, the cut at
the first stop, the stub's id folding, stub sizes, the paired CI and the FLORES+ scorer path."""

from pathlib import Path

import pytest

from dllm_planners.analysis import nemotron_smoke as S
from dllm_planners.data.schema import DatasetItem


def agree(pard=(0.5, 0.5), ar=(0.5, 0.5)):
    def mode(p, c):
        return {"padded": {"share_identical": p}, "control": {"share_identical": c}}

    return {"batch": 32, "modes": {"pard": mode(*pard), "ar": mode(*ar)}}


def test_decision_padded_only_when_padding_passes_and_identity_holds_in_both_modes():
    ok = S.decide({"pass": True}, agree(pard=(0.6, 0.5), ar=(0.5, 0.5)))
    assert ok == {"batching": "padded", "batch": 32, "reasons": [], "status": "proposal"}
    bad_pad = S.decide({"pass": False}, agree())
    assert bad_pad["batching"] == "length-bucketed"
    assert bad_pad["reasons"] == ["artificial padding failed"]
    worse = S.decide({"pass": True}, agree(ar=(0.4, 0.5)))
    assert worse["batching"] == "length-bucketed" and worse["reasons"][0].startswith("ar:")
    missing = S.decide(None, None)
    assert missing["batching"] == "length-bucketed" and len(missing["reasons"]) == 2


def test_until_stop_keeps_the_first_stop_and_nothing_after():
    assert S.until_stop([5, 6, 11, 7, 11], (11,)) == [5, 6, 11]
    assert S.until_stop([5, 6], (11,)) == [5, 6]


def test_fold_maps_into_the_tiny_vocabulary():
    folded = S._fold([0, 11, 100, 511, 512, 131071])
    assert folded[:4] == [0, 11, 100, 511]
    assert all(200 <= x < S.STUB_VOCAB for x in folded[4:])


def test_stub_sizes_yield_to_explicit_flags():
    cfg = S.SmokeConfig(out_dir=Path("x"), datasets_dir=Path("d"))
    stub = S.stub_config(cfg, n_quality=7)
    assert stub.stub and stub.batch_sizes == (2, 4) and stub.max_new_tokens == 64
    assert stub.n_quality == cfg.n_quality  # explicit: left for the caller to set


def test_paired_ci_includes_zero_for_no_difference_and_excludes_it_for_a_shift():
    zero = S.paired_ci({f"i{k}": 0.0 for k in range(20)}, seed=0)
    assert zero["mean"] == 0 and zero["ci95"] == [0.0, 0.0] and zero["includes_zero"]
    shift = S.paired_ci({f"i{k}": 1.0 for k in range(20)}, seed=0)
    assert shift["includes_zero"] is False
    assert S.paired_ci({}, seed=0)["includes_zero"] is None


def test_bench_scorer_flores_path_gives_corpus_chrf():
    pytest.importorskip("sacrebleu")
    items = {
        f"flores-es-{k:04d}": DatasetItem(
            id=f"flores-es-{k:04d}",
            lang="es",
            text="Translate",
            source="test",
            license="test",
            author="test",
            reference=ref,
        )
        for k, ref in enumerate(["El gato duerme.", "La casa es grande."])
    }
    texts = dict(zip(items, ["El gato duerme.", "Una casa\nextra"], strict=True))
    out = S.bench_scorer(items, texts)
    assert out["metric"] == "chrf++,corpus"
    assert out["per_item"]["flores-es-0000"] == pytest.approx(100.0)
    assert 0 < out["corpus"] < 100
