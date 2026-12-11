"""Tests of numbers_extra: unit tests on synthetic payloads and rows (hand-computed values) and
an integration test on the real data (skipped without `results/comparison-final`)."""

import numbers_exp1 as E
import numbers_extra as X
import paperlib as P
import pytest


def test_word_rule_stats_conflict_uses_the_files_own_denominator():
    payload = {
        "models": {
            "m": {
                "by_language": {
                    "es": {
                        "candidates": 200,
                        "token_agree": 150,
                        "pairs": 100,
                        "pair_agree": 90,
                        "samples": 7,
                        "steps": 1000,
                        "steps_multi": 40,
                        "steps_conflict_changed": 10,
                    }
                }
            }
        }
    }
    es = X.word_rule_stats(payload)["es"]
    assert es["token"] == pytest.approx(75.0)
    assert es["pair"] == pytest.approx(90.0)
    assert es["conflict"] == pytest.approx(25.0)  # 10 / 40, not 10 / 1000


def test_prompts_by_source_reads_kept():
    payload = {"counts": {"by_source": {"gsm8k-es": {"kept": 6}, "bactrian-x": {"kept": 5}}}}
    assert X.prompts_by_source(payload) == {"gsm8k-es": 6, "bactrian-x": 5}


def test_filter_rejections_sums_over_sources_and_keeps_bactrian_caps():
    payload = {
        "counts": {
            "by_source": {
                "gsm8k-es": {"rejected": {"capped": 12, "not_spanish": 9, "wrong_answer": 5}},
                "bactrian-x": {"rejected": {"capped": 20, "not_spanish": 7}},
                "other": {},
            }
        }
    }
    out = X.filter_rejections(payload)
    assert out["capped"] == 32
    assert out["capped.bactrian-x"] == 20
    assert out["capped.gsm8k-es"] == 12
    assert out["not_spanish"] == 16
    assert out["wrong_answer"] == 5


def _row(pair, bench, lang, *, num, multi, words=50, lang_instr=""):
    return {
        "experiment": "synthetic",
        "model": E.QWEN,
        "benchmark": bench,
        "setting": "ar-gen-b16",
        "lang": lang,
        "pair": pair,
        "bw_non_word": str(num),
        "bw_splice": "0",
        "bw_words": str(words),
        "bw_multi": str(multi),
        "ifeval_has_language_instr": lang_instr,
    }


def test_pooled_breaks_per_multi_is_a_ratio_of_sums_with_the_ifeval_exclusion():
    rows = []
    for bench in ("mgsm", "flores"):
        rows += [
            _row("p1", bench, "es", num=1, multi=10),
            _row("p2", bench, "es", num=3, multi=30),
            _row("p1", bench, "en", num=0, multi=20),
            _row("p2", bench, "en", num=2, multi=20),
        ]
    # IFEval: i2 asks for a response language in English only; the pair is dropped in both.
    rows += [
        _row("i1", "ifeval", "es", num=4, multi=20),
        _row("i1", "ifeval", "en", num=2, multi=20),
        _row("i2", "ifeval", "es", num=100, multi=100),
        _row("i2", "ifeval", "en", num=100, multi=100, lang_instr="true"),
    ]
    idx = P.index_cells(rows)
    excl = P.ifeval_language_exclusion(idx)
    assert excl == {"i2"}
    out = X.pooled_breaks_per_multi(idx, excl, E.DECODERS["qwen"])
    # es: 2 x (1 + 3) + 4 = 12 breaks over 2 x 40 + 20 = 100 multi-token words
    assert out["es"] == pytest.approx((12.0, 100.0, 12.0))
    # en: 2 x (0 + 2) + 2 = 6 breaks over 2 x 40 + 20 = 100; a ratio of sums, not a mean of ratios
    assert out["en"] == pytest.approx((6.0, 100.0, 6.0))


@pytest.fixture(scope="module")
def reg():
    root = P.default_data_root()
    if not (root / "results" / "comparison-final").exists():
        pytest.skip("results/comparison-final absent from the data root")
    r = P.Registry(root)
    X.register_word_rule(r)
    X.register_design_constants(r)
    X.register_qwen_pooled(r)
    X.register_ft_data(r)
    return r


NEW_KEYS = {
    "design.val.precision": "0.80",
    "design.val.kappa": "0.60",
    "design.sheet.flagged": "100",
    "design.sheet.unflagged": "50",
    "design.sheet.unflagged.planned.lo": "400",
    "design.sheet.unflagged.planned.hi": "800",
    "design.zipf.prefix": "3.0",
    "ifeval.es.difflists": "64",
    "ifeval.es.prompts": "541",
    "ifeval.es.difflang": "18",
    "ifeval.es.langtargets": "31",
    "r3.conflict.es": "26.5",
    "r3.conflict.en": "5.3",
    "ft.data.src.gsm8k": "6,587",
    "ft.data.src.bactrian": "5,000",
    "ft.data.rej.cap": "2,191",
    "ft.data.rej.cap.bactrian": "2,079",
    "ft.data.rej.lang": "1,266",
    "ft.data.rej.wrong": "527",
    "ft.loss.topk": "200",
    "ft.val.n": "256",
}


def test_new_keys_exist_with_their_values(reg):
    for key, shown in NEW_KEYS.items():
        assert reg.display(key) == shown, key


def test_qwen_pooled_rates_are_exploratory(reg):
    for lang, shown in (("es", "0.48"), ("en", "3.91")):
        e = reg.entries[f"c2.pooled.qwen.{lang}.permulti"]
        assert e.status == "exploratory"
        assert e.display == shown


def test_filter_drops_add_up_to_the_rejected_total(reg):
    drops = sum(reg.value(k) for k in ("ft.data.rej.cap", "ft.data.rej.lang", "ft.data.rej.wrong"))
    assert drops == 3984  # n_rejected of filter-v1.manifest.json


def test_cost_total_sums_the_parts_of_the_compute_table():
    r = P.Registry(".")  # no data access: the parts are injected as entries
    for i, key in enumerate(X.COST_PARTS):
        r.entries[key] = P.Entry(
            key=key, value=1.0 + i, display="", kind="literal", fmt=".2f", source="synthetic"
        )
    X.register_cost_total(r)
    assert r.value("cost.total") == pytest.approx(sum(1.0 + i for i in range(7)))
    assert r.display("cost.total") == "28.00"
    assert len(X.COST_PARTS) == 7
