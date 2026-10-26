"""Type-level rates in the summary and the paired contrast against the one-token-per-step
reference (analysis/aggregate.py, analysis/paired.py) on hand-built rows: real Spanish words with
chosen token splits, scored by the real scorer. No model, no tokenizer."""

import pytest

from dllm_planners.analysis.aggregate import summary_rows
from dllm_planners.analysis.paired import PAIRED_COLUMNS, paired_rows
from dllm_planners.metrics.broken_words import (
    cell_tag,
    decoding_fields,
    reference_kind,
    score_sample,
)
from tests.support.word_traces import make_manifest, make_result, toks

REGIME = {"block_size": 32, "max_new_tokens": 64}
REF = {"rule": "top-k-schedule", "params": {"steps": 64}}  # steps == max_new_tokens
PAR = {"rule": "top-k-schedule", "params": {"steps": 32}}

# El equipo ganó hoy: every word known, nothing broken.
CLEAN = toks("El", (["equ", "ipo"], [1, 2]), (["gan", "ó"], [3, 4]), "hoy", fwd0=5)
# El equipo golaro golaro golaro hoy: 3 of 4 scored multi-token words are OOV (token level),
# 1 of 2 distinct ones (type level); 3 broken words of 6, 1 broken type of 4 (el, equipo,
# golaro, hoy).
MIX = toks(
    "El",
    (["equ", "ipo"], [1, 2]),
    (["gol", "aro"], [3, 3]),
    (["gol", "aro"], [4, 4]),
    (["gol", "aro"], [5, 5]),
    "hoy",
    fwd0=6,
)
# No multi-token word: the OOV rates of this sample are undefined.
SHORT = toks("El", "hoy")


def cell(setting, samples, *, count, model="m", seed=0, regime=REGIME, temperature=0.0):
    run_id = f"x-{model}-{setting}-s{seed}"
    manifest = make_manifest(run_id, count=count, regime=regime, seed=seed, temperature=temperature)
    meta = {
        "experiment": "x",
        "run_id": run_id,
        "cell_id": setting,
        "model": model,
        "setting": setting,
        "seed": seed,
        "git_sha": None,
    }
    rows = []
    for sid, tokens in samples.items():
        rows += score_sample(make_result(tokens, sample_id=sid), manifest, meta=meta)
    return rows


def one(rows, **match):
    hits = [r for r in rows if all(r[k] == v for k, v in match.items())]
    assert len(hits) == 1, hits
    return hits[0]


# --- reference detection --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("count", "regime", "expected"),
    [
        ({"rule": "threshold", "params": {"tau": 1.0}}, REGIME, "threshold tau=1.0"),
        ({"rule": "threshold", "params": {"tau": 1}}, REGIME, "threshold tau=1.0"),
        ({"rule": "threshold", "params": {"tau": 0.9}}, REGIME, None),
        (REF, REGIME, "schedule steps=max_new_tokens"),
        (PAR, REGIME, None),
        (
            {"rule": "top-k-schedule-dream", "params": {"steps": 256, "eps": 0.001}},
            {"block_size": 256, "max_new_tokens": 256, "steps": 256},
            "schedule steps=max_new_tokens",
        ),
        ({"rule": "top-k-schedule", "params": {}}, {**REGIME, "steps": 64}, None),
        ({"rule": "top-k", "params": {"k": 2}}, REGIME, None),
    ],
)
def test_reference_kind_from_the_manifest(count, regime, expected):
    manifest = make_manifest(count=count, regime=regime)
    assert reference_kind(manifest) == expected


def test_sample_row_carries_the_pairing_fields():
    manifest = make_manifest(count=REF, regime=REGIME, temperature=0.1, top_p=0.9)
    rows = score_sample(make_result(CLEAN, after_stop=[(" zzz", 40)]), manifest)
    sample = one(rows, kind="sample")
    assert sample["reference"] == "schedule steps=max_new_tokens"
    assert sample["temperature"] == 0.1 and sample["top_p"] == 0.9
    assert sample["max_new_tokens"] == 64
    assert sample["kept_text"] == "El equipo ganó hoy"  # cut before the stop token


# --- type-level rates in the summary --------------------------------------------------------


def test_type_rates_are_macro_averages_of_distinct_words():
    rows = cell("a", {"p1": MIX, "p2": CLEAN}, count=PAR)
    (s,) = summary_rows(rows)
    assert s["oov_rate"] == pytest.approx(3 / 6)  # token level, pooled: unchanged
    assert s["oov_type_rate"] == pytest.approx((1 / 2 + 0) / 2)
    assert s["combined_type_rate"] == pytest.approx((1 / 4 + 0) / 2)
    for name in ("oov_type_rate", "combined_type_rate"):
        lo, hi = s[f"{name}_lo"], s[f"{name}_hi"]
        assert 0 <= lo <= s[name] <= hi <= 2 * s[name]


def test_type_rates_leave_out_samples_with_an_undefined_rate():
    (s,) = summary_rows(cell("a", {"p1": MIX, "p2": SHORT}, count=PAR))
    assert s["oov_type_rate"] == pytest.approx(1 / 2)  # SHORT has no scored multi-token word
    assert s["combined_type_rate"] == pytest.approx((1 / 4 + 0) / 2)


def test_type_rates_count_an_oov_duplicate_type_once():
    # golaro golaro: one broken type of two (golaro, hoy)
    tokens = toks((["gol", "aro"], [1, 1]), (["gol", "aro"], [1, 1]), "hoy", fwd0=2)
    (s,) = summary_rows(cell("a", {"p1": tokens}, count=PAR))
    assert s["oov_type_rate"] == pytest.approx(1.0)
    assert s["combined_type_rate"] == pytest.approx(1 / 2)


# --- paired contrast ------------------------------------------------------------------------


def test_paired_difference_over_common_prompts():
    rows = cell("steps64", {"p1": CLEAN, "p2": CLEAN, "p3": CLEAN}, count=REF)
    rows += cell("steps32", {"p1": MIX, "p2": CLEAN}, count=PAR)
    (p,) = paired_rows(rows)
    assert set(p) <= set(PAIRED_COLUMNS)
    assert p["status"] == "ok"
    assert p["model"] == "m" and p["seed"] == 0
    assert p["reference_setting"] == "steps64" and p["parallel_setting"] == "steps32"
    assert p["reference_run_id"] == "x-m-steps64-s0" and p["parallel_run_id"] == "x-m-steps32-s0"
    assert p["reference_kind"] == "schedule steps=max_new_tokens"
    assert p["n_prompts"] == 2 and p["identical_outputs"] == 1
    assert p["d_oov_rate"] == pytest.approx((3 / 4 + 0) / 2)
    assert p["d_oov_type_rate"] == pytest.approx((1 / 2 + 0) / 2)
    assert p["d_combined_rate"] == pytest.approx((3 / 6 + 0) / 2)
    assert p["d_combined_type_rate"] == pytest.approx((1 / 4 + 0) / 2)
    assert p["d_dup_rate"] == pytest.approx((2 / 5 + 0) / 2)  # golaro-golaro twice in 5 pairs
    assert p["oov_rate_ref"] == 0.0 and p["oov_rate_par"] == pytest.approx(3 / 8)
    assert p["d_oov_rate_n"] == 2
    assert 0 <= p["d_oov_rate_lo"] <= p["d_oov_rate"] <= p["d_oov_rate_hi"] <= 3 / 4
    summary = {s["setting"]: s for s in summary_rows(rows)}
    for side, setting in (("ref", "steps64"), ("par", "steps32")):
        kept = summary[setting]["kept_tokens_per_reveal_fwd"]
        assert p[f"kept_tokens_per_reveal_fwd_{side}"] == pytest.approx(kept)


def test_identical_outputs_give_a_zero_difference():
    samples = {"p1": MIX, "p2": CLEAN}
    rows = cell("steps64", samples, count=REF) + cell("steps32", samples, count=PAR)
    (p,) = paired_rows(rows)
    assert p["identical_outputs"] == 2 == p["n_prompts"]
    for name in ("oov_rate", "oov_type_rate", "dup_rate", "combined_rate", "combined_type_rate"):
        assert p[f"d_{name}"] == 0.0 == p[f"d_{name}_lo"] == p[f"d_{name}_hi"]


def test_a_prompt_with_an_undefined_rate_drops_out_of_that_difference_only():
    rows = cell("steps64", {"p1": CLEAN, "p2": CLEAN}, count=REF)
    rows += cell("steps32", {"p1": SHORT, "p2": MIX}, count=PAR)
    (p,) = paired_rows(rows)
    assert p["n_prompts"] == 2
    assert p["d_oov_rate_n"] == 1 and p["d_oov_rate"] == pytest.approx(3 / 4)
    assert p["d_combined_rate_n"] == 2


def test_threshold_reference_pairs_every_other_tau_of_the_group():
    t = {tau: {"rule": "threshold", "params": {"tau": tau}} for tau in (1.0, 0.9, 0.7)}
    rows = cell("tau1.0", {"p1": CLEAN}, count=t[1.0])
    rows += cell("tau0.9", {"p1": CLEAN}, count=t[0.9])
    rows += cell("tau0.7", {"p1": MIX}, count=t[0.7])
    out = paired_rows(rows)
    assert {r["parallel_setting"] for r in out} == {"tau0.9", "tau0.7"}
    assert {r["reference_setting"] for r in out} == {"tau1.0"}
    assert one(out, parallel_setting="tau0.9")["identical_outputs"] == 1
    assert one(out, parallel_setting="tau0.7")["reference_kind"] == "threshold tau=1.0"


def test_groups_split_by_model_seed_and_sampling():
    rows = cell("steps64", {"p1": CLEAN}, count=REF, seed=0)
    rows += cell("steps32", {"p1": MIX}, count=PAR, seed=1)  # no reference with seed 1
    rows += cell("steps32", {"p1": MIX}, count=PAR, model="other")  # no reference for "other"
    rows += cell("steps32", {"p1": MIX}, count=PAR, temperature=0.5)  # other sampling
    out = paired_rows(rows)
    assert len(out) == 3
    assert all(r["status"] == "no_reference" for r in out)
    assert all(r["d_oov_rate"] is None and r["reference_setting"] is None for r in out)


def test_a_group_with_two_references_is_not_paired():
    # same model, seed and decoding fields: a threshold and a schedule reference
    rows = cell("steps64", {"p1": CLEAN}, count=REF)
    rows += cell("tau1.0", {"p1": CLEAN}, count={"rule": "threshold", "params": {"tau": 1.0}})
    rows += cell("steps32", {"p1": MIX}, count=PAR)
    (p,) = paired_rows(rows)
    assert p["status"] == "ambiguous_reference"
    assert p["parallel_setting"] == "steps32" and p["d_oov_rate"] is None
    assert p["reference_setting"] == "steps64|tau1.0"


@pytest.mark.parametrize(
    "other",
    [{**REGIME, "alg": "entropy"}, {**REGIME, "block_size": 16}],
    ids=["alg", "block_size"],
)
def test_groups_that_differ_in_decoding_each_pair_with_their_own_reference(other):
    # same model, seed and temperature; the second group differs only in alg or block_size
    rows = cell("steps64", {"p1": CLEAN}, count=REF)
    rows += cell("steps32", {"p1": CLEAN}, count=PAR)
    rows += cell("steps64-o", {"p1": MIX}, count=REF, regime=other)
    rows += cell("steps32-o", {"p1": MIX}, count=PAR, regime=other)
    out = paired_rows(rows)
    assert {r["status"] for r in out} == {"ok"}
    assert one(out, parallel_setting="steps32")["reference_setting"] == "steps64"
    assert one(out, parallel_setting="steps32-o")["reference_setting"] == "steps64-o"
    assert all(r["identical_outputs"] == 1 for r in out)  # each pairs within its own group


def test_a_parallel_cell_without_a_reference_of_its_decoding_is_not_paired():
    rows = cell("steps64", {"p1": CLEAN}, count=REF)
    rows += cell("steps32", {"p1": MIX}, count=PAR, regime={**REGIME, "alg": "entropy"})
    (p,) = paired_rows(rows)
    assert p["status"] == "no_reference" and p["alg"] == "entropy"


def test_seed_groups_each_pair_with_their_own_reference():
    rows = []
    for seed, par in ((0, CLEAN), (1, MIX)):
        rows += cell("steps64", {"p1": CLEAN}, count=REF, seed=seed)
        rows += cell("steps32", {"p1": par}, count=PAR, seed=seed)
    out = paired_rows(rows)
    assert [(r["seed"], r["status"]) for r in out] == [(0, "ok"), (1, "ok")]
    assert one(out, seed=0)["reference_run_id"] == "x-m-steps64-s0"
    assert one(out, seed=1)["reference_run_id"] == "x-m-steps64-s1"
    assert one(out, seed=0)["identical_outputs"] == 1 and one(out, seed=1)["d_oov_rate"] > 0


def test_tagged_cells_pair_within_their_tag():
    t = {tau: {"rule": "threshold", "params": {"tau": tau}} for tau in (1.0, 0.9)}
    rows = cell("tau1.0-greedy", {"p1": CLEAN}, count=t[1.0])
    rows += cell("tau0.9-greedy", {"p1": CLEAN}, count=t[0.9])
    rows += cell("tau0.9", {"p1": MIX}, count=t[0.9])  # untagged: no untagged reference
    out = paired_rows(rows)
    tagged = one(out, parallel_setting="tau0.9-greedy")
    assert tagged["status"] == "ok" and tagged["reference_setting"] == "tau1.0-greedy"
    assert tagged["tag"] == "greedy"
    assert one(out, parallel_setting="tau0.9")["status"] == "no_reference"


@pytest.mark.parametrize(
    ("setting", "tag"),
    [
        ("tau0.9", None),
        ("tau0.9-greedy", "greedy"),
        ("steps64-b16-x", "b16-x"),
        ("tau1e-05", None),
        ("threshold x co-reveal [tau=0.9]", None),
        (None, None),
    ],
)
def test_cell_tag_from_the_setting_slug(setting, tag):
    assert cell_tag(setting) == tag


def test_decoding_fields_from_the_manifest():
    manifest = make_manifest(count=REF, regime={**REGIME, "alg": "entropy"}, temperature=0.1)
    manifest["prompt"] = {"chat": True, "chat_template_kwargs": {}, "system": None}
    assert decoding_fields(manifest, "steps64-greedy") == {
        "temperature": 0.1,
        "top_p": None,
        "max_new_tokens": 64,
        "block_size": 32,
        "alg": "entropy",
        "chat": True,
        "dtype": "auto",
        "tag": "greedy",
    }


def test_a_reference_scored_before_the_fields_blames_the_missing_fields():
    rows = cell("steps64", {"p1": CLEAN}, count=REF) + cell("steps32", {"p1": MIX}, count=PAR)
    old = []
    for r in rows:
        if r["kind"] == "sample" and r["setting"] == "steps64":
            r = {k: v for k, v in r.items() if k not in ("reference", "block_size")}
        old.append(r)
    out = paired_rows(old)
    assert one(out, parallel_setting="steps64")["status"] == "no_pairing_fields"
    assert one(out, parallel_setting="steps32")["status"] == "reference_missing_fields"


def test_rows_scored_before_the_pairing_fields_are_reported_not_paired():
    rows = cell("steps64", {"p1": CLEAN}, count=REF) + cell("steps32", {"p1": MIX}, count=PAR)
    old = []
    for r in rows:
        if r["kind"] == "sample":
            r = {k: v for k, v in r.items() if k not in ("reference", "max_new_tokens")}
        old.append(r)
    out = paired_rows(old)
    assert {r["status"] for r in out} == {"no_pairing_fields"}
    assert {r["parallel_setting"] for r in out} == {"steps64", "steps32"}


def test_no_common_prompt_is_reported():
    rows = cell("steps64", {"p1": CLEAN}, count=REF) + cell("steps32", {"p2": MIX}, count=PAR)
    (p,) = paired_rows(rows)
    assert p["status"] == "no_common_prompts" and p["n_prompts"] == 0
    assert p["d_oov_rate"] is None
