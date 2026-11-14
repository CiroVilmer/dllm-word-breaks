# ruff: noqa: E501, B905, E741, E731
"""Checkpoint 2 plots 32 and 34 and tables 38 and 41 (E3b grouping arms at k = 2), 2026-11-14.

Research note: vault/10-research/investigations/2026-11-14-checkpoint2-arm-plots.md.

Two stages, one script (as checkpoint 1's plots/make_plots.py):
1. derive (only with --analysis-root): reads the per-item rows (`items.csv`) and per-word rows
   (`metrics/broken_words@2/*.jsonl`) of the four arms (`results/cp2-arms-{mgsm,ifeval}/`) and of
   the co-reveal k = 2 reference (`results/cp1-main-{mgsm,ifeval}/`, setting k2-b16, not rerun),
   none of them in git; checks them against the committed aggregates; writes cell-level CSVs to
   plots/data/ and tables/table38.{md,csv}, tables/table41.{md,csv}. Read-only on the root.
2. plot: reads plots/data/ and writes plots/*.png.

Reuses src/dllm_planners/analysis: items (rows, tau 2.0 rebuild, contrast rows), table37 (word
breaks, IFEval response-language exclusion, descriptive cells, scores) and contrasts (paired
bootstrap). Everything is descriptive: no label, no Holm.

Run (from the repo root):
  uv run --with matplotlib python results/comparison-final/checkpoint-2/plots/make_plots.py results [--analysis-root <root with results/cp2-arms-* and results/cp1-main-*>]
"""

import csv
import json
import random
import re
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(sys.argv[1])
ANALYSIS = None
if "--analysis-root" in sys.argv:
    ANALYSIS = Path(sys.argv[sys.argv.index("--analysis-root") + 1])
CK = R / "comparison-final" / "checkpoint-2"
CK1 = R / "comparison-final" / "checkpoint-1"
T = CK / "tables"
OUT = CK / "plots"
DATA = OUT / "data"
DATA.mkdir(parents=True, exist_ok=True)

MODEL = "fast-dllm-v2-7b"
BENCH = ("mgsm", "ifeval")
SCOPES = ("pooled", *BENCH)
BNAME = {"mgsm": "MGSM", "ifeval": "IFEval", "pooled": "MGSM + IFEval"}
SCORE_NAME = {"mgsm": "exact match", "ifeval": "prompt-level strict"}
LANGS = ("es", "en")
LNAME = {"es": "Spanish", "en": "English"}
CO = "k2-b16"
ARMS = {
    "k2-gopw-b16": "one-per-word",
    "k2-grp-b16": "random-paced",
    "k2-gnap-b16": "no-adjacent-pair",
    "k2-gsb-b16": "shifted-boundary (placebo)",
}
NAME = {CO: "co-reveal", **ARMS}
SETTINGS = (CO, *ARMS)
GROUPING = {
    CO: (None, "co-reveal"),
    "k2-gopw-b16": ("one-per-word",),
    "k2-grp-b16": ("random-paced",),
    "k2-gnap-b16": ("no-adjacent-pair",),
    "k2-gsb-b16": ("shifted-boundary",),
}
# (a, b): a - b. Arm minus co-reveal, then the two one-per-word contrasts of the prompt.
COMPARISONS = [(s, CO) for s in ARMS] + [
    ("k2-gopw-b16", "k2-grp-b16"),
    ("k2-gopw-b16", "k2-gsb-b16"),
]
TAUS = (1.5, 2.0)
N_BOOT = 10_000
SEED = 0
ES, EN = "#c2410c", "#1d4ed8"
COL = {"es": ES, "en": EN}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

BASE_FOOT = (
    "NVIDIA L4, bf16, Fast-dLLM v2 7B, global batch 16 (finished rows keep), greedy, top-k k = 2 x grouping arm (ADR-0014). "
    "co-reveal k = 2 is checkpoint 1's cell (Ciro's VM, runs at b5d9364), the arms ran on Franco's VM (runs at bebc986); "
    "token identity between the two VMs was not measured. Word breaks = non_word + splice per 100 words (det2), "
    "unvalidated metric (no human labels). Descriptive, no label. Not reviewed by a human."
)


def footer(fig, text):
    fig.text(
        0.01,
        0.005,
        textwrap.fill(f"{BASE_FOOT} {text}", int(fig.get_figwidth() * 20)),
        fontsize=6,
        color="#555",
        ha="left",
        va="bottom",
    )


def save(fig, name, bottom=0.1, top=1.0):
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, out, cols=None):
    cols = cols or list(out[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in out:
            w.writerow(
                {
                    c: (
                        f"{r[c]:.6g}" if isinstance(r[c], float) else ("" if r[c] is None else r[c])
                    )
                    for c in cols
                }
            )


# =============================================================================================
# Stage 1: derive (needs the analysis root)
# =============================================================================================


def load_rows():
    """Arm rows + co-reveal k2-b16 rows, both benchmarks, with their original experiment."""
    from dllm_planners.analysis import items as I

    out = []
    for b in BENCH:
        arms = I.read_items_csv(ANALYSIS / f"results/cp2-arms-{b}/items.csv")
        co = [
            r
            for r in I.read_items_csv(ANALYSIS / f"results/cp1-main-{b}/items.csv")
            if r["setting"] == CO
        ]
        for r in arms + co:
            assert r["model"] == MODEL and r["k"] == 2 and r["rate_kind"] == "topk", r["item_id"]
            assert r["grouping_rule"] in GROUPING[r["setting"]], (r["setting"], r["grouping_rule"])
            assert r["bw_scorer"] == "broken_words@2" and r["bw_tau"] == 1.5
            assert r["tag"] == "b16" and r["split"] == "main"  # batch_size is the realized one
        out += arms + co
    return out


def check_ids(rs, log):
    """Same item ids in every setting, per benchmark and language."""
    n_bad = 0
    for b in BENCH:
        for lang in LANGS:
            ids = {
                s: sorted(
                    r["item_id"]
                    for r in rs
                    if r["benchmark"] == b and r["lang"] == lang and r["setting"] == s
                )
                for s in SETTINGS
            }
            ref = ids[CO]
            for s, v in ids.items():
                if v != ref:
                    n_bad += 1
                    log.append(
                        f"  - DIFF item ids {b} {lang} {s}: {len(v)} vs co-reveal {len(ref)}"
                    )
            log_n = len(ref)
        log.append(
            f"- Item ids, {BNAME[b]}: the same {log_n} ids per language in co-reveal and the four arms ({'0' if not n_bad else n_bad} differ)."
        )
    if n_bad:
        raise SystemExit("item ids differ between the arms and co-reveal")


def relabel(rs):
    """contrast_rows refuses rows from two experiments; co-reveal (cp1-main-*) and the arms
    (cp2-arms-*) use the same dataset file (same sha256), checked here. Copies only."""
    out = []
    for b in BENCH:
        part = [r for r in rs if r["benchmark"] == b]
        shas = {r["dataset_sha"] for r in part}
        conds = {r["prompt_condition"] for r in part}
        assert len(shas) == 1 and len(conds) == 1, (b, shas, conds)
        out += [
            {**r, "source_experiment": r["experiment"], "experiment": f"e3b-k2-{b}"} for r in part
        ]
    return out


def parse_result_counts():
    """The worker's hand-arithmetic counts in RESULT.md (no exclusion): {(bench, name, lang, tau): (wb, words)}."""
    text = (CK / "RESULT.md").read_text(encoding="utf-8")
    out = {}
    for b, head in (
        ("mgsm", "MGSM (200 items per language):"),
        ("ifeval", "IFEval (491 items per language):"),
    ):
        block = text.split(head, 1)[1].split("\n\n", 2)[1]
        for line in block.splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) != 5 or not re.search(r"\(\d", cells[1]):
                continue
            name = cells[0].replace(" (checkpoint 1)", "")
            num = lambda s: int(s.replace(",", ""))  # noqa: E731
            es15 = re.search(r"\(([\d,]+) / ([\d,]+)\)", cells[1])
            en15 = re.search(r"\(([\d,]+) / ([\d,]+)\)", cells[2])
            out[(b, name, "es", 1.5)] = (num(es15[1]), num(es15[2]))
            out[(b, name, "en", 1.5)] = (num(en15[1]), num(en15[2]))
            out[(b, name, "es", 2.0)] = (num(re.search(r"\(([\d,]+)\)", cells[3])[1]), num(es15[2]))
            out[(b, name, "en", 2.0)] = (num(re.search(r"\(([\d,]+)\)", cells[4])[1]), num(en15[2]))
    return out


def check_result_counts(by_tau, log):
    hand = parse_result_counts()
    n_bad = 0
    for (b, name, lang, tau), want in sorted(hand.items()):
        s = next(k for k, v in NAME.items() if v == name)
        cell = [
            r
            for r in by_tau[tau]
            if r["benchmark"] == b and r["setting"] == s and r["lang"] == lang
        ]
        got = (
            sum(r["bw_non_word"] + r["bw_splice"] for r in cell),
            sum(r["bw_words"] for r in cell),
        )
        if got != want:
            n_bad += 1
            log.append(f"  - DIFF RESULT.md {b} {name} {lang} tau {tau}: mine {got}, worker {want}")
    log.append(
        f"- Word breaks / words without the exclusion vs the worker's hand arithmetic in RESULT.md (5 settings incl. co-reveal x 2 benchmarks x 2 languages x tau 1.5 and 2.0): {len(hand)} cells, {n_bad} differ."
    )


def check_summary(by_tau, log):
    """Arm counts vs results/cp2-arms-*/summary_broken_words_v2.csv, both taus."""
    n = n_bad = 0
    for b in BENCH:
        for w in rows(R / f"cp2-arms-{b}/summary_broken_words_v2.csv"):
            tau = float(w["tau"])
            cell = [
                r
                for r in by_tau[tau]
                if r["benchmark"] == b and r["setting"] == w["setting"] and r["lang"] == w["lang"]
            ]
            mine = (
                len(cell),
                sum(r["bw_words"] for r in cell),
                sum(r["bw_non_word"] for r in cell),
                sum(r["bw_splice"] for r in cell),
                sum(r["bw_duplicate"] for r in cell),
            )
            theirs = tuple(
                int(w[c]) for c in ("n_samples", "n_words", "n_non_word", "n_splice", "n_duplicate")
            )
            n += 1
            if mine != theirs:
                n_bad += 1
                log.append(
                    f"  - DIFF summary {b} {w['setting']} {w['lang']} tau {tau}: mine {mine}, worker {theirs}"
                )
    log.append(
        f"- Arm counts (n_samples, n_words, n_non_word, n_splice, n_duplicate) vs results/cp2-arms-*/summary_broken_words_v2.csv, tau 1.5 and 2.0: {n} cells, {n_bad} differ."
    )


def check_coreveal_descriptive(prep15, log):
    """co-reveal k = 2 with the exclusion vs checkpoint 1's tables/ksweep-k2/table37_descriptive.csv."""
    from dllm_planners.analysis import table37 as T37

    mine = {
        (d["scope"], d["lang"]): d
        for d in T37.descriptive([r for r in prep15 if r["setting"] == CO])
        if d["scope"] in BENCH
    }
    cols = ("n_samples", "words", "word_break", "duplicate", "loop_samples")
    n_bad = n = 0
    for w in rows(CK1 / "tables/ksweep-k2/table37_descriptive.csv"):
        if w["setting"] != CO or w["scope"] not in BENCH:
            continue
        n += 1
        d = mine[(w["scope"], w["lang"])]
        if tuple(d[c] for c in cols) != tuple(int(w[c]) for c in cols):
            n_bad += 1
            log.append(
                f"  - DIFF co-reveal descriptive {w['scope']} {w['lang']}: mine {tuple(d[c] for c in cols)}, checkpoint 1 {tuple(w[c] for c in cols)}"
            )
    es = mine[("ifeval", "es")]["word_break_per_100"]
    log.append(
        f"- co-reveal k = 2 with the IFEval exclusion (n_samples, words, word_break, duplicate, loop_samples) vs checkpoint-1/tables/ksweep-k2/table37_descriptive.csv, MGSM and IFEval x 2 languages: {n} cells, {n_bad} differ (IFEval es: {es:.2f} per 100 words)."
    )


def check_scores(rs, log):
    """Scores with the same bootstrap as the worker (table37.quality_scores, 10,000, seed 0)."""
    from dllm_planners.analysis import table37 as T37

    want = {}
    for w in rows(T / "scores.csv"):
        want[(w["experiment"], w["setting"], w["lang"])] = w
    for w in rows(CK1 / "tables/main/scores.csv"):
        if w["setting"] == CO and w["experiment"] in ("cp1-main-mgsm", "cp1-main-ifeval"):
            want[(w["experiment"], w["setting"], w["lang"])] = w
    orig = [{**r, "experiment": r["source_experiment"]} for r in rs]
    got = T37.quality_scores(orig, n_resamples=N_BOOT, seed=SEED)
    n_bad = 0
    for g in got:
        w = want[(g["experiment"], g["setting"], g["lang"])]
        if any(abs(g[c] - float(w[c])) > 1e-12 for c in ("score", "ci95_low", "ci95_high")) or g[
            "n_items"
        ] != int(w["n_items"]):
            n_bad += 1
            log.append(
                f"  - DIFF score {g['experiment']} {g['setting']} {g['lang']}: mine {g['score']} [{g['ci95_low']}, {g['ci95_high']}], committed {w['score']} [{w['ci95_low']}, {w['ci95_high']}]"
            )
    log.append(
        f"- Task scores and their CI95 (table37.quality_scores, 10,000, seed 0) vs checkpoint-2/tables/scores.csv (arms) and checkpoint-1/tables/main/scores.csv (co-reveal k2-b16): {len(got)} cells, {n_bad} differ."
    )


def check_tpf(rs, log):
    n_bad = 0
    for b in BENCH:
        for w in rows(R / f"cp2-arms-{b}/summary.csv"):
            sub = [r for r in rs if r["benchmark"] == b and r["setting"] == w["setting"]]
            a = sum(r["n_content"] for r in sub) / sum(r["n_content_fwds"] for r in sub)
            if abs(a - float(w["kept_tokens_per_reveal_fwd"])) > 1e-4:
                n_bad += 1
                log.append(
                    f"  - DIFF tokens per reveal forward {b} {w['setting']}: mine {a:.5f}, worker {w['kept_tokens_per_reveal_fwd']}"
                )
    log.append(
        f"- Tokens per reveal forward (n_content / n_content_fwds, both languages) vs kept_tokens_per_reveal_fwd of results/cp2-arms-*/summary.csv: 8 cells, {n_bad} differ (tolerance 1e-4)."
    )


def contrast(rs, stats, metric, a, b, lang, scope):
    """Paired bootstrap of cell a minus cell b over item pairs (pooled: strata = benchmarks)."""
    from dllm_planners.analysis import contrasts as C
    from dllm_planners.analysis import items as I

    where = lambda r: (
        r["lang"] == lang
        and r["setting"] in (a, b)
        and (scope == "pooled" or r["benchmark"] == scope)
    )  # noqa: E731
    if scope == "pooled":
        out, strata, dropped = I.contrast_rows_pooled(rs, stats, where=where)
    else:
        (out, dropped), strata = I.contrast_rows(rs, stats, where=where), None
    assert dropped == 0, (stats, a, b, lang, scope, dropped)
    ca, cb = (MODEL, a, lang), (MODEL, b, lang)
    res = C.bootstrap_contrast(
        out, {ca: 1.0, cb: -1.0}, metric, n_resamples=N_BOOT, seed=SEED, strata=strata, strict=True
    )
    return res, ca, cb


def derive_contrasts(prep, raw, log):
    """Plot 32: word breaks (exclusion, tau 1.5 and 2.0) per scope, and scores per benchmark."""
    from dllm_planners.analysis import contrasts as C

    out = []
    for a, b in COMPARISONS:
        for lang in LANGS:
            for tau in TAUS:
                for scope in SCOPES:
                    res, ca, cb = contrast(
                        prep[tau], "word_break_per_100", C.broken_words_per_100(), a, b, lang, scope
                    )
                    out.append(
                        {
                            "a": a,
                            "b": b,
                            "comparison": f"{NAME[a]} - {NAME[b]}",
                            "outcome": "word_breaks_per_100",
                            "tau": tau,
                            "scope": scope,
                            "lang": lang,
                            "estimate": res.estimate,
                            "ci95_low": res.ci_low,
                            "ci95_high": res.ci_high,
                            "value_a": res.cell_values[ca],
                            "value_b": res.cell_values[cb],
                            "n_items": res.n_items[ca],
                            "n_resamples": N_BOOT,
                            "seed": SEED,
                        }
                    )
            for scope in BENCH:
                res, ca, cb = contrast(
                    raw,
                    "quality_primary",
                    C.mean_metric("accuracy", scale=100.0, name="score_pp"),
                    a,
                    b,
                    lang,
                    scope,
                )
                out.append(
                    {
                        "a": a,
                        "b": b,
                        "comparison": f"{NAME[a]} - {NAME[b]}",
                        "outcome": f"score_pp ({SCORE_NAME[scope]})",
                        "tau": "",
                        "scope": scope,
                        "lang": lang,
                        "estimate": res.estimate,
                        "ci95_low": res.ci_low,
                        "ci95_high": res.ci_high,
                        "value_a": res.cell_values[ca],
                        "value_b": res.cell_values[cb],
                        "n_items": res.n_items[ca],
                        "n_resamples": N_BOOT,
                        "seed": SEED,
                    }
                )
    write_csv(DATA / "contrasts.csv", out)
    log.append(
        f"- Plot 32 contrasts: {len(out)} rows written to plots/data/contrasts.csv (paired bootstrap over item pairs, {N_BOOT:,} resamples, seed {SEED}; pooled stratified by benchmark; strict: no item dropped)."
    )
    return out


def derive_table38(raw, prep15, log):
    from dllm_planners.analysis import contrasts as C
    from dllm_planners.analysis import table37 as T37

    desc = {(d["scope"], d["setting"], d["lang"]): d for d in T37.descriptive(prep15)}
    out = []
    for scope in (*BENCH, "pooled"):
        for s in SETTINGS:
            for lang in LANGS:
                sub = [
                    r
                    for r in raw
                    if r["setting"] == s
                    and r["lang"] == lang
                    and (scope == "pooled" or r["benchmark"] == scope)
                ]
                ok = [r for r in sub if r["nfe_to_last_content"]]
                row = {
                    "scope": scope,
                    "setting": s,
                    "arm": NAME[s],
                    "lang": lang,
                    "n_items": len(sub),
                    "tpf_content": sum(r["n_content"] for r in ok)
                    / sum(r["nfe_to_last_content"] for r in ok),
                    "tpf_raw": sum(r["n_revealed"] for r in sub) / sum(r["nfe_total"] for r in sub),
                    "decode_steps": sum(r["nfe_decode"] for r in sub),
                    "shortfall_steps": sum(r["shortfall_steps"] for r in sub),
                    "shortfall_step_rate": sum(r["shortfall_steps"] for r in sub)
                    / sum(r["nfe_decode"] for r in sub),
                    "shortfall_positions_per_item": sum(r["shortfall_positions"] for r in sub)
                    / len(sub),
                    "requested_per_item": sum(r["requested_total"] for r in sub) / len(sub),
                    "nfe_total_per_item": sum(r["nfe_total"] for r in sub) / len(sub),
                    "gen_forwards_per_word": sum(r["nfe_gen"] for r in sub)
                    / sum(r["out_words"] for r in sub),
                    "extra_nfe_per_item": 0.0 if s == CO else None,
                    "extra_nfe_ci95_low": None,
                    "extra_nfe_ci95_high": None,
                    "nfe_geo_ratio": 1.0 if s == CO else None,
                    "nfe_geo_ratio_ci95_low": None,
                    "nfe_geo_ratio_ci95_high": None,
                    "repetition_per_100": desc[(scope, s, lang)]["repetition_per_100"],
                    "loop_sample_rate": desc[(scope, s, lang)]["loop_sample_rate"],
                    "items_without_content": len(sub) - len(ok),
                }
                if s != CO:
                    res, _, _ = contrast(
                        raw,
                        "nfe",
                        C.mean_metric("count", name="nfe_total_mean"),
                        s,
                        CO,
                        lang,
                        scope,
                    )
                    row.update(
                        extra_nfe_per_item=res.estimate,
                        extra_nfe_ci95_low=res.ci_low,
                        extra_nfe_ci95_high=res.ci_high,
                    )
                    res, _, _ = contrast(raw, "nfe", C.log_mean(), s, CO, lang, scope)
                    row.update(
                        nfe_geo_ratio=float(np.exp(res.estimate)),
                        nfe_geo_ratio_ci95_low=float(np.exp(res.ci_low)),
                        nfe_geo_ratio_ci95_high=float(np.exp(res.ci_high)),
                    )
                if s == CO:
                    assert row["shortfall_steps"] == 0, "co-reveal has shortfall 0 by construction"
                out.append(row)
    write_csv(T / "table38.csv", out)

    def f(v, d=2):
        return "n/a" if v is None else f"{v:.{d}f}"

    md = [
        "# Table 38: validity of each E3b arm at k = 2 (checkpoint 2, descriptive)",
        "",
        "Fast-dLLM v2 7B, top-k k = 2 x grouping arm (ADR-0014), batch 16 (finished rows keep), greedy, main items (MGSM 200, IFEval 491 per language), NVIDIA L4, bf16. "
        "co-reveal k = 2 is checkpoint 1's cell (Ciro's VM), not rerun; the arms ran on Franco's VM; token identity between the VMs was not measured. "
        "Measured; descriptive (no test, no label); not reviewed by a human. Layout: spec-final shells.md T3b.1. Generated by `plots/make_plots.py`.",
        "",
        "- tpf_content = content tokens / forwards up to the one that revealed the last content token (sums over items); tpf_raw = revealed tokens / all forwards (`nfe_total`).",
        "- Shortfall: a step reveals fewer than requested = min(k, candidates) (ADR-0014). Step rate = steps with a shortfall / decode steps; T3b.1's `steps_total` is read as `nfe_decode` (one decode step = one decode forward) [hypothesis: same quantity]. Positions = mean shortfall positions per item.",
        "- Extra forwards: paired difference of the mean `nfe_total` per item, arm minus co-reveal, CI95 by paired bootstrap over item pairs (10,000, seed 0; pooled stratified by benchmark); the ratio is the geometric-mean ratio (exp of the mean per-item log ratio). Forward counts are per row in a batch-16 run and can depend on the batch.",
        "- Forwards per word = (decode + commit forwards) / output words (prefill out). Repetition = duplicates per 100 words; loop sample = duplicates >= 15% of the words. Repetition and loops use the IFEval response-language exclusion (as table 37); the other columns use all items.",
        "",
        "| Scope | Arm | Lang | tpf_content | tpf_raw | Shortfall steps (rate) | Shortfall positions / item | Forwards / item | Extra forwards / item [CI95] | Forward ratio [CI95] | Forwards / word | Duplicates / 100 words | Loop samples |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in out:
        extra = (
            "0 (reference)"
            if r["setting"] == CO
            else f"{r['extra_nfe_per_item']:+.1f} [{r['extra_nfe_ci95_low']:+.1f}, {r['extra_nfe_ci95_high']:+.1f}]"
        )
        ratio = (
            "1 (reference)"
            if r["setting"] == CO
            else f"{f(r['nfe_geo_ratio'], 3)} [{f(r['nfe_geo_ratio_ci95_low'], 3)}, {f(r['nfe_geo_ratio_ci95_high'], 3)}]"
        )
        md.append(
            f"| {BNAME[r['scope']]} | {r['arm']} | {r['lang']} | {f(r['tpf_content'], 3)} | {f(r['tpf_raw'], 3)} | {r['shortfall_steps']:,} ({100 * r['shortfall_step_rate']:.1f}%) | {f(r['shortfall_positions_per_item'], 1)} | "
            f"{f(r['nfe_total_per_item'], 1)} | {extra} | {ratio} | {f(r['gen_forwards_per_word'], 3)} | {f(r['repetition_per_100'])} | {100 * r['loop_sample_rate']:.1f}% |"
        )
    (T / "table38.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log.append(
        "- Table 38: co-reveal has 0 shortfall steps in every cell (checked; 0 by construction)."
    )
    return out


def word_rows(experiment, run_id):
    path = ANALYSIS / f"results/{experiment}/metrics/broken_words@2/{run_id}.jsonl"
    with open(path, encoding="utf-8") as f:
        for line in f:
            if '"kind": "word"' in line:
                yield json.loads(line)


def derive_mechanism(raw, excl, prep15, log, rng):
    """Plot 34 per arm and table 41 for one-per-word, from the per-word rows (tau 1.5)."""
    runs = sorted(
        {(r["source_experiment"], r["run_id"], r["setting"], r["benchmark"]) for r in raw}
    )
    pair_of = {(r["benchmark"], r["item_id"]): r["pair"] for r in raw}
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    per_cell = Counter()
    examples = []
    for exp, run_id, s, b in runs:
        for d in word_rows(exp, run_id):
            assert d["setting"] == s and d["tau"] == 1.5
            if pair_of[(b, d["sample_id"])] in excl or d["skip"] is not None:
                continue
            wb = d["subtype"] in ("non_word", "splice")
            per_cell[(b, s, d["lang"])] += int(wb)
            if wb and s == "k2-gopw-b16":
                examples.append(
                    {
                        "benchmark": b,
                        "lang": d["lang"],
                        "item_id": d["sample_id"],
                        "word": d["word"],
                        "subtype": d["subtype"],
                        "pieces": "|".join(d["piece_texts"]),
                        "reveal_fwds": " ".join(map(str, d["reveal_fwds"])),
                        "splice_donor": d.get("splice_donor") or "",
                        "context": d["context"].replace("\n", " "),
                    }
                )
            if not d["multi_token"] or not d["reveal_fwds"]:
                continue
            m = max(Counter(d["reveal_fwds"]).values())
            agg[(s, d["lang"], "1" if m == 1 else "2" if m == 2 else "3+")][
                f"{b}:{d['sample_id']}"
            ][0 if wb else 1] += 1
    n_bad = 0
    for b in BENCH:
        for s in SETTINGS:
            for lang in LANGS:
                it = sum(
                    r["bw_word_break"]
                    for r in prep15
                    if r["benchmark"] == b and r["setting"] == s and r["lang"] == lang
                )
                if it != per_cell[(b, s, lang)]:
                    n_bad += 1
                    log.append(
                        f"  - DIFF word rows vs items {b} {s} {lang}: {per_cell[(b, s, lang)]} vs {it}"
                    )
    log.append(
        f"- Word breaks counted from the per-word jsonl rows vs items.csv (IFEval exclusion applied), per benchmark x setting x language: 20 cells, {n_bad} differ."
    )
    out = []
    for (s, lang, bn), samples in sorted(agg.items()):
        arr = np.array([[a, a + c] for a, c in samples.values()], dtype=float)
        n = len(arr)
        cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=2000).astype(np.float64)
        rep = 100 * (cnt @ arr[:, 0]) / (cnt @ arr[:, 1])
        lo, hi = np.percentile(rep, [2.5, 97.5])
        out.append(
            {
                "setting": s,
                "arm": NAME[s],
                "lang": lang,
                "bin": bn,
                "n_samples": n,
                "n_multi_words": int(arr[:, 1].sum()),
                "word_breaks": int(arr[:, 0].sum()),
                "wb_per_100_multi": 100 * arr[:, 0].sum() / arr[:, 1].sum(),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
            }
        )
    write_csv(DATA / "mechanism.csv", out)
    for s in SETTINGS:
        for lang in LANGS:
            tot = sum(r["n_multi_words"] for r in out if r["setting"] == s and r["lang"] == lang)
            co = sum(
                r["n_multi_words"]
                for r in out
                if r["setting"] == s and r["lang"] == lang and r["bin"] != "1"
            )
            log.append(
                f"- Plot 34, {NAME[s]}, {lang}: {co:,} of {tot:,} multi-token words had 2 or more pieces revealed in one forward."
            )
    return examples


def derive_table41(examples, log):
    picked = []
    for lang in LANGS:
        pool = sorted(
            (e for e in examples if e["lang"] == lang),
            key=lambda e: (e["benchmark"], e["item_id"], e["context"], e["word"]),
        )
        picked += random.Random(0).sample(pool, 6)
        log.append(
            f"- Table 41 pool, one-per-word k = 2, {lang}: {len(pool):,} word breaks (non_word + splice, IFEval exclusion applied); 6 drawn with random.Random(0).sample over the pool sorted by (benchmark, item_id, context, word)."
        )
    write_csv(T / "table41.csv", picked)
    md = [
        "# Table 41: qualitative examples of broken words (checkpoint 2, one-per-word, k = 2)",
        "",
        "Fast-dLLM v2 7B, top-k k = 2 x one-per-word (ADR-0014), batch 16, greedy; main items of MGSM and IFEval (IFEval response-language exclusion applied). "
        "Word break = detector det2 subtype `non_word` or `splice` at Zipf tau 1.5 (broken_words@2). Six per language, drawn with `random.Random(0).sample` from all one-per-word word breaks "
        "of that language, sorted by (benchmark, item_id, context, word). Generated by `plots/make_plots.py` from the per-word rows (`results/cp2-arms-*/metrics/broken_words@2/*k2-gopw-b16*.jsonl`, not in git; "
        "the counts match the worker's, see plots/data/checks.md). Pieces = the word's tokens; reveal forwards = the forward that revealed each piece (equal numbers = revealed in the same forward; one-per-word allows one piece per word as R3 reads the predicted tokens at that step, so for the final output words it is rare but measured; why is not checked). "
        "The flags are unvalidated (no human labels); these are examples, not evidence of a rate. Not reviewed by a human.",
        "",
        "| Lang | Benchmark | Item | Word | Subtype | Pieces | Reveal forwards | Context |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in picked:
        ctx = e["context"]
        if len(ctx) > 140:
            i = ctx.find("[[")
            ctx = ("..." if i > 60 else "") + ctx[max(0, i - 60) : i + 80] + "..."
        donor = f" (donor: {e['splice_donor']})" if e["splice_donor"] else ""
        pieces = " ".join(f"`{p}`" for p in e["pieces"].split("|"))
        md.append(
            f"| {e['lang']} | {BNAME[e['benchmark']]} | {e['item_id']} | {e['word']} | {e['subtype']}{donor} | {pieces} | {e['reveal_fwds']} | {ctx.replace('|', '/')} |"
        )
    (T / "table41.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def derive():
    from dllm_planners.analysis import items as I
    from dllm_planners.analysis import table37 as T37

    log = [
        "# Derivation checks (written by make_plots.py)",
        "",
        "Analysis root: per-item and per-word rows of the four arms (results/cp2-arms-*) and of the co-reveal k = 2 reference (results/cp1-main-*, setting k2-b16). Compared with the committed aggregates:",
        "",
    ]
    rng = np.random.default_rng(SEED)
    rs = load_rows()
    check_ids(rs, log)
    rs20 = I.rows_at_tau(rs, 2.0, results_root=ANALYSIS / "results")
    raw = relabel(rs)
    raw20 = relabel(rs20)
    noex = {1.5: T37._prepare(raw, "all")[0], 2.0: T37._prepare(raw20, "all")[0]}
    prep = {1.5: T37._prepare(raw, "word_break")[0], 2.0: T37._prepare(raw20, "word_break")[0]}
    _, excluded = T37.exclude_response_language(raw)
    excl = {e["pair"] for e in excluded}
    log.append(f"- IFEval response-language exclusion: {len(excl)} pairs (checkpoint 1: 28).")
    check_result_counts(noex, log)
    check_summary(noex, log)
    check_coreveal_descriptive(prep[1.5], log)
    check_scores(raw, log)
    check_tpf(raw, log)
    derive_contrasts(prep, raw, log)
    derive_table38(raw, prep[1.5], log)
    ex = derive_mechanism(raw, excl, prep[1.5], log, rng)
    derive_table41(ex, log)
    (DATA / "checks.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if ANALYSIS is not None:
    derive()

# =============================================================================================
# Stage 2: plots
# =============================================================================================
CON = rows(DATA / "contrasts.csv")


def get(a, b, outcome, scope, lang, tau=""):
    for r in CON:
        same_tau = (
            r["tau"] == "" if tau == "" else (r["tau"] != "" and float(r["tau"]) == float(tau))
        )
        if (
            r["a"] == a
            and r["b"] == b
            and r["outcome"].startswith(outcome)
            and r["scope"] == scope
            and r["lang"] == lang
            and same_tau
        ):
            return r
    raise KeyError((a, b, outcome, scope, lang, tau))


# ---------- plot 32: forest plot ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 7.2), gridspec_kw={"width_ratios": [1.15, 1]})
labels, y = [], 0
ypos = {}
for a, b in COMPARISONS:
    for scope in SCOPES:
        ypos[(a, b, scope)] = y
        labels.append(
            f"{NAME[a]} − {NAME[b]}, {BNAME[scope]}" if scope == "pooled" else f"    {BNAME[scope]}"
        )
        y += 1
    y += 0.6
ax = axes[0]
ax.axvspan(-1, 1, color="#999", alpha=0.18, label="±1 (table 37 margin, for scale only)")
ax.axvline(0, color="k", lw=0.7)
for (a, b, scope), yy in ypos.items():
    for i, lang in enumerate(LANGS):
        off = (i - 0.5) * 0.32
        r = get(a, b, "word_breaks", scope, lang, 1.5)
        est = float(r["estimate"])
        ax.plot(
            [float(r["ci95_low"]), float(r["ci95_high"])], [yy + off] * 2, color=COL[lang], lw=1.3
        )
        ax.plot(
            est,
            yy + off,
            "o",
            color=COL[lang],
            ms=5 if scope == "pooled" else 3.5,
            label=f"{LNAME[lang]}, Zipf τ 1.5"
            if (a, b, scope) == (COMPARISONS[0][0], CO, "pooled")
            else None,
        )
        r2 = get(a, b, "word_breaks", scope, lang, 2.0)
        ax.plot(
            float(r2["estimate"]),
            yy + off,
            "D",
            mfc="white",
            color=COL[lang],
            ms=3.5,
            mew=0.9,
            label=f"{LNAME[lang]}, τ 2.0 (sensitivity)"
            if (a, b, scope) == (COMPARISONS[0][0], CO, "pooled")
            else None,
        )
ax.set_yticks(list(ypos.values()), labels, fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("difference in word breaks per 100 words (a − b)")
ax.set_title("Word breaks (non_word + splice), IFEval response-language exclusion", fontsize=9)
ax.grid(alpha=0.3, axis="x")
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.955))
ax = axes[1]
ax.axvline(0, color="k", lw=0.7)
for (a, b, scope), yy in ypos.items():
    if scope == "pooled":
        continue
    for i, lang in enumerate(LANGS):
        off = (i - 0.5) * 0.32
        r = get(a, b, "score_pp", scope, lang)
        ax.plot(
            [float(r["ci95_low"]), float(r["ci95_high"])], [yy + off] * 2, color=COL[lang], lw=1.3
        )
        ax.plot(float(r["estimate"]), yy + off, "o", color=COL[lang], ms=3.5)
ax.set_yticks(
    list(ypos.values()),
    ["" if k[2] == "pooled" else f"{BNAME[k[2]]} ({SCORE_NAME[k[2]]})" for k in ypos],
    fontsize=7,
)
ax.set_ylim(axes[0].get_ylim())
ax.set_xlabel("difference in score, percentage points (a − b)")
ax.set_title("Score per benchmark (no pooled score)", fontsize=9)
ax.grid(alpha=0.3, axis="x")
fig.suptitle(
    "Plot 32: each E3b arm minus co-reveal at k = 2, and one-per-word minus two controls (Fast-dLLM v2, B = 16)",
    fontsize=10,
)
footer(
    fig,
    "Points: a − b; bars: CI95, paired percentile bootstrap over item pairs (the same items in both cells), 10,000 resamples, seed 0; pooled = MGSM + IFEval, stratified by benchmark, word-weighted. "
    "Hollow diamonds: the same difference at Zipf τ 2.0 (no interval drawn; see plots/data/contrasts.csv). Word breaks exclude the IFEval items that ask for another response language (and their pairs); scores use all items. "
    "MGSM 200 and IFEval 491 pairs per language. No Holm correction and no label (checkpoint 2 is descriptive). Source: plots/data/contrasts.csv.",
)
save(fig, "plot32-arms-forest.png", bottom=0.1, top=0.92)

# ---------- plot 34: mechanism per arm ----------
MECH = {(r["setting"], r["lang"], r["bin"]): r for r in rows(DATA / "mechanism.csv")}
BINS = ("1", "2", "3+")
present = [bn for bn in BINS if any(k[2] == bn for k in MECH)]
fig, axes = plt.subplots(1, len(SETTINGS), figsize=(13, 4.0), sharey=True)
for ax, s in zip(axes, SETTINGS):
    for i, lang in enumerate(LANGS):
        xs = np.arange(len(present)) + (i - 0.5) * 0.36
        cells = [MECH.get((s, lang, bn)) for bn in present]
        yv = np.array([float(c["wb_per_100_multi"]) if c else np.nan for c in cells])
        lo = np.array([float(c["ci95_low"]) if c else np.nan for c in cells])
        hi = np.array([float(c["ci95_high"]) if c else np.nan for c in cells])
        ax.bar(
            xs,
            yv,
            0.34,
            color=COL[lang],
            alpha=0.85,
            label=LNAME[lang],
            yerr=[yv - lo, hi - yv],
            capsize=2,
            error_kw={"lw": 0.8},
        )
        for x, c in zip(xs, cells):
            if c:
                ax.text(
                    x,
                    float(c["ci95_high"]) + 1.0,
                    f"n={int(c['n_multi_words']):,}",
                    rotation=90,
                    fontsize=5.5,
                    ha="center",
                    va="bottom",
                    color="#333",
                )
            else:
                ax.text(
                    x,
                    1.0,
                    "none",
                    rotation=90,
                    fontsize=5.5,
                    ha="center",
                    va="bottom",
                    color="#333",
                )
    ax.set_xticks(range(len(present)), ["1 (no co-reveal)" if bn == "1" else bn for bn in present])
    ax.set_xlabel("max pieces of a word in one forward")
    ax.set_title(NAME[s], fontsize=9)
    ax.grid(alpha=0.3, axis="y")
axes[0].set_ylabel("word breaks per 100 multi-token words")
axes[0].legend(fontsize=7)
footer(
    fig,
    "Multi-token words scored by broken_words@2 (det2, Zipf τ 1.5; skipped words out), MGSM + IFEval main items pooled, IFEval exclusion applied. Bin = the largest number of the word's tokens revealed in the same forward (from reveal_fwds); at k = 2 it is at most 2. "
    "one-per-word allows one piece per word as R3 reads the predicted tokens at that step; the bins use the final output words, and a few one-per-word words still land in bin 2 (counts in plots/data/checks.md; that predicted and final words differ is the likely reason, not checked). CI95: bootstrap over samples, 2,000 resamples, seed 0. Observational: words revealed together differ in other ways (length, position, confidence); not a causal estimate. n = words in the bin. Source: plots/data/mechanism.csv.",
)
save(fig, "plot34-mechanism-arms.png", bottom=0.15)
print("plots written to", OUT)
