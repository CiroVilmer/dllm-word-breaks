# ruff: noqa: E501, E731
"""Checkpoint 3 plots 33 and 34, table 39, the PARD minus threshold tau = 0.9 contrast and the word
breaks vs score figure (frontier, PARD, Qwen2.5-7B AR anchor), 2026-11-15.

Research note: vault/10-research/investigations/2026-11-15-checkpoint3-plots.md.

Two stages, one script (as the checkpoint 1 and 2 renderers):
1. derive (only with --rows-root and --cp1-root): reads the per-item rows (`items.csv`) and per-word
   rows (`metrics/broken_words@2/*.jsonl`), none of them in git:
   - <rows-root>/results/cp3-{dllm,ar}-*/ (this checkpoint), cp2-arms-*/ (checkpoint 2 arms at k = 2)
     and cp1-llada-*/ (LLaDA items, for its forwards per word);
   - <cp1-root>/results/cp1-main-{mgsm,flores,ifeval}/ (checkpoint 1: co-reveal k = 1, 2, 4, 8 and
     threshold tau = 0.9, the references; not rerun).
   Checks them against the committed aggregates (plots/data/checks.md) and writes plots/data/*.csv,
   tables/table39.{csv,md} and tables/pard_vs_threshold.{csv,md}. Read-only on both roots.
2. plot: reads plots/data/ and writes plots/*.png.

Reuses src/dllm_planners/analysis: items (rows, tau 2.0 rebuild, contrast rows), table37 (word
breaks, IFEval response-language exclusion, scores) and contrasts (paired bootstrap). Everything
is descriptive: no label, no Holm.

Run (from the repo root):
  uv run --with matplotlib python results/comparison-final/checkpoint-3/plots/make_plots.py results [--rows-root <dllm-planners checkout> --cp1-root <dllm-planners-analysis checkout>]
"""

import csv
import json
import re
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

R = Path(sys.argv[1])
ROWS = CP1 = None
if "--rows-root" in sys.argv:
    ROWS = Path(sys.argv[sys.argv.index("--rows-root") + 1])
if "--cp1-root" in sys.argv:
    CP1 = Path(sys.argv[sys.argv.index("--cp1-root") + 1])
CK = R / "comparison-final" / "checkpoint-3"
CK1 = R / "comparison-final" / "checkpoint-1"
CK2 = R / "comparison-final" / "checkpoint-2"
T = CK / "tables"
OUT = CK / "plots"
DATA = OUT / "data"
DATA.mkdir(parents=True, exist_ok=True)

V2, QWEN, LLADA = "fast-dllm-v2-7b", "qwen2.5-7b-instruct-ar", "llada-8b-instruct"
LANGS = ("es", "en")
BN = {"mgsm": "MGSM", "ifeval": "IFEval", "flores": "FLORES+", "pooled": "MGSM + IFEval"}
N_BOOT, SEED = 10_000, 0
ES, EN = "#c2410c", "#1d4ed8"
COL = {"es": ES, "en": EN}
SHADES = {"es": ("#fdd9c4", "#f08a4b", "#9a3412"), "en": ("#d6e2fb", "#6b93ea", "#1e3a8a")}
PCT = {"mgsm": True, "ifeval": True, "flores": False}
YLAB = {
    "mgsm": "exact match (%)",
    "ifeval": "prompt-level strict (%)",
    "flores": "chrF++ de corpus (0–100)",
}

# cell key -> (family, k, label, source experiment prefix, setting by benchmark, model, checkpoint)
CELLS = {
    "co-k1": ("co-reveal", 1, "co-reveal k = 1", "cp1-main", {"*": "k1-b16"}, V2, 1),
    "co-k2": ("co-reveal", 2, "co-reveal k = 2", "cp1-main", {"*": "k2-b16"}, V2, 1),
    "co-k4": ("co-reveal", 4, "co-reveal k = 4", "cp1-main", {"*": "k4-b16"}, V2, 1),
    "co-k8": ("co-reveal", 8, "co-reveal k = 8", "cp1-main", {"*": "k8-b16"}, V2, 1),
    "tau": ("threshold", None, "threshold τ = 0,9", "cp1-main", {"*": "tau0.9-b16"}, V2, 1),
    "opw-k2": ("one-per-word", 2, "one-per-word k = 2", "cp2-arms", {"*": "k2-gopw-b16"}, V2, 2),
    "opw-k4": ("one-per-word", 4, "one-per-word k = 4", "cp3-dllm", {"*": "k4-gopw-b16"}, V2, 3),
    "opw-k8": ("one-per-word", 8, "one-per-word k = 8", "cp3-dllm", {"*": "k8-gopw-b16"}, V2, 3),
    "rp-k2": ("random-paced", 2, "random-paced k = 2", "cp2-arms", {"*": "k2-grp-b16"}, V2, 2),
    "rp-k4": ("random-paced", 4, "random-paced k = 4", "cp3-dllm", {"*": "k4-grp-b16"}, V2, 3),
    "rp-k8": ("random-paced", 8, "random-paced k = 8", "cp3-dllm", {"*": "k8-grp-b16"}, V2, 3),
    "nap-k2": (
        "no-adjacent-pair",
        2,
        "no-adjacent-pair k = 2",
        "cp2-arms",
        {"*": "k2-gnap-b16"},
        V2,
        2,
    ),
    "sb-k2": (
        "shifted-boundary",
        2,
        "shifted-boundary k = 2",
        "cp2-arms",
        {"*": "k2-gsb-b16"},
        V2,
        2,
    ),
    "pard": ("PARD", None, "PARD τ = 0,9", "cp3-dllm", {"*": "ptau0.9-b16"}, V2, 3),
    "llada-k1": (
        "LLaDA",
        1,
        "LLaDA k = 1",
        "cp1-llada",
        {"mgsm": "steps512", "flores": "steps128"},
        LLADA,
        1,
    ),
    "llada-k4": (
        "LLaDA",
        4,
        "LLaDA k = 4",
        "cp1-llada",
        {"mgsm": "steps128", "flores": "steps32"},
        LLADA,
        1,
    ),
    "qwen": ("Qwen2.5-7B (AR)", None, "Qwen2.5-7B AR", "cp3-ar", {"*": "ar-gen-b16"}, QWEN, 3),
}
BENCH_OF = {
    "cp1-main": ("mgsm", "flores", "ifeval"),
    "cp2-arms": ("mgsm", "ifeval"),
    "cp3-dllm": ("mgsm", "ifeval"),
    "cp3-ar": ("mgsm", "flores", "ifeval"),
    "cp1-llada": ("mgsm", "flores"),
}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

BASE_FOOT = (
    "NVIDIA L4, bf16, greedy. Fast-dLLM v2 7B and Qwen2.5-7B at global batch 16 (finished rows keep); LLaDA-8B at batch 1 on 25% of the items. "
    "Checkpoint 1 cells (co-reveal k = 1, 2, 4, 8, threshold τ = 0.9, LLaDA) ran on Ciro's VM (b5d9364; MGSM k = 1 at 6276f06), checkpoint 2 arms on Franco's VM (bebc986), "
    "checkpoint 3 cells (one-per-word and random-paced k = 4, 8, PARD τ = 0.9, Qwen) on Franco's VM (c1f400e); token identity across VMs not measured. "
    "Word breaks = (non_word + splice) per 100 words, det2, Zipf τ 1.5, IFEval response-language exclusion (28 pairs); unvalidated metric (no human labels). "
    "Descriptive, no label. Not reviewed by a human."
)


def cell_setting(key, b):
    s = CELLS[key][4]
    return s.get(b, s.get("*"))


def footer(fig, text, width=None):
    fig.text(
        0.01,
        0.005,
        textwrap.fill(f"{BASE_FOOT} {text}", width or int(fig.get_figwidth() * 19)),
        fontsize=6.6,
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
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})


# =============================================================================================
# Stage 1: derive
# =============================================================================================


def load():
    """{experiment: items rows} for every cell's experiment and benchmark."""
    from dllm_planners.analysis import items as I

    out = {}
    for prefix, benches in BENCH_OF.items():
        root = CP1 if prefix == "cp1-main" else ROWS
        for b in benches:
            exp = f"{prefix}-{b}"
            out[exp] = I.read_items_csv(root / f"results/{exp}/items.csv")
    for exp, rs in out.items():
        for r in rs:
            assert (
                r["bw_scorer"] == "broken_words@2"
                and r["bw_tau"] == 1.5
                and r["split"].startswith("main")
            ), (exp, r["item_id"], r["split"])
    return out


def cell_rows(data, key, b):
    prefix, model = CELLS[key][3], CELLS[key][5]
    exp = f"{prefix}-{b}"
    if exp not in data:
        return []
    s = cell_setting(key, b)
    out = [r for r in data[exp] if r["setting"] == s]
    assert out and all(r["model"] == model for r in out), (key, b, s)
    return out


def boot_ratio(num, den):
    rng = np.random.default_rng(SEED)
    n = len(num)
    c = rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(np.float64)
    lo, hi = np.percentile(100 * (c @ num) / (c @ den), [2.5, 97.5])
    return float(lo), float(hi)


def derive_cells(data, log):
    """One row per (benchmark, cell, language): forwards per word, word breaks [CI95], score [CI95]."""
    from dllm_planners.analysis import table37 as T37

    scores = {}
    for exp, rs in data.items():
        for s in T37.quality_scores(rs, n_resamples=N_BOOT, seed=SEED):
            scores[(exp, s["setting"], s["lang"])] = s
    out = []
    for key, (family, k, label, prefix, _, model, ck) in CELLS.items():
        for b in BENCH_OF[prefix]:
            rs = cell_rows(data, key, b)
            T37._check_stamp(rs)
            kept, _ = T37.exclude_response_language(rs)
            for lang in LANGS:
                allr = [r for r in rs if r["lang"] == lang]
                wbr = [
                    r
                    for r in kept
                    if r["lang"] == lang and r["bw_words"] and T37.word_break_count(r) is not None
                ]
                num = np.array([T37.word_break_count(r) for r in wbr], float)
                den = np.array([r["bw_words"] for r in wbr], float)
                lo, hi = (None, None) if family == "LLaDA" else boot_ratio(num, den)
                sc = scores[(f"{prefix}-{b}", cell_setting(key, b), lang)]
                out.append(
                    {
                        "benchmark": b,
                        "cell": key,
                        "family": family,
                        "k": k,
                        "label": label,
                        "checkpoint": ck,
                        "model": model,
                        "experiment": f"{prefix}-{b}",
                        "setting": cell_setting(key, b),
                        "lang": lang,
                        "n_items": len(allr),
                        "nfe_gen": sum(r["nfe_gen"] for r in allr),
                        "out_words": sum(r["out_words"] for r in allr),
                        "fwd_per_word": sum(r["nfe_gen"] for r in allr)
                        / sum(r["out_words"] for r in allr),
                        "words_noexcl": sum(r["bw_words"] for r in allr),
                        "word_breaks_noexcl": sum(T37.word_break_count(r) for r in allr),
                        "n_items_wb": len(wbr),
                        "words": int(den.sum()),
                        "word_breaks": int(num.sum()),
                        "wb_per_100": 100 * num.sum() / den.sum(),
                        "wb_ci95_low": lo,
                        "wb_ci95_high": hi,
                        "score": sc["score"],
                        "score_ci95_low": None if family == "LLaDA" else sc["ci95_low"],
                        "score_ci95_high": None if family == "LLaDA" else sc["ci95_high"],
                        "score_metric": sc["metric"],
                        "n_items_score": sc["n_items"],
                    }
                )
    write_csv(DATA / "cells.csv", out)
    log.append(
        f"- Cells: {len(out)} rows (benchmark x cell x language) written to plots/data/cells.csv: forwards per output word = sum(nfe_gen) / sum(out_words) over all items; word breaks with the IFEval exclusion, CI95 percentile bootstrap over the cell's items ({N_BOOT:,} resamples, seed {SEED}, ratio of sums); scores with table37.quality_scores (same bootstrap as scores.csv). LLaDA: no CI."
    )
    return out


# --------------------------------------------------------------------------------------------- checks
def parse_result(text):
    """The worker's hand arithmetic (no exclusion): {(bench, row name, lang, tau): (wb, words or None)}."""
    out = {}
    num = lambda s: int(s.replace(",", ""))
    for b, head in (
        ("mgsm", "MGSM (200 items per language):"),
        ("ifeval", "IFEval (491 items per language):"),
        ("union", "Union of MGSM and IFEval, τ 1.5"),
    ):
        block = text.split(head, 1)[1].split("\n\n", 2)[1]
        for line in block.splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 3 or not re.search(r"\(\d", cells[1]):
                continue
            for j, lang in ((1, "es"), (2, "en")):
                m = re.search(r"\(([\d,]+) / ([\d,]+)\)", cells[j])
                out[(b, cells[0], lang, 1.5)] = (num(m[1]), num(m[2]))
            if b != "union":
                for j, lang in ((3, "es"), (4, "en")):
                    m = re.search(r"\(([\d,]+)\)", cells[j])
                    if m:
                        out[(b, cells[0], lang, 2.0)] = (num(m[1]), None)
    block = text.split("### Qwen2.5-7B-Instruct AR anchor", 1)[1]
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 5 or not re.search(r"\(\d", cells[1]):
            continue
        b = {"MGSM": "mgsm", "IFEval": "ifeval", "FLORES+": "flores"}[cells[0].split(" (")[0]]
        for j, lang in ((1, "es"), (2, "en")):
            m = re.search(r"\(([\d,]+) / ([\d,]+)\)", cells[j])
            out[(b, "Qwen", lang, 1.5)] = (num(m[1]), num(m[2]))
        for j, lang in ((3, "es"), (4, "en")):
            m = re.search(r"\(([\d,]+)\)", cells[j])
            out[(b, "Qwen", lang, 2.0)] = (num(m[1]), None)
    return out


RESULT_NAME = {
    "co-reveal k = 4 (checkpoint 1)": "co-k4",
    "one-per-word k = 4": "opw-k4",
    "random-paced k = 4": "rp-k4",
    "co-reveal k = 8 (checkpoint 1)": "co-k8",
    "one-per-word k = 8": "opw-k8",
    "random-paced k = 8": "rp-k8",
    "threshold τ = 0.9 (checkpoint 1)": "tau",
    "PARD τ = 0.9": "pard",
    "Qwen": "qwen",
}


def counts(rs, lang):
    c = [r for r in rs if r["lang"] == lang]
    return (sum(r["bw_non_word"] + r["bw_splice"] for r in c), sum(r["bw_words"] for r in c))


def check_all(data, at20, cells, log):
    from dllm_planners.analysis import table37 as T37

    # 1. cp3 counts vs the worker's summaries, both taus
    n = bad = 0
    for exp in (
        "cp3-dllm-mgsm",
        "cp3-dllm-ifeval",
        "cp3-ar-mgsm",
        "cp3-ar-ifeval",
        "cp3-ar-flores",
    ):
        for w in rows(R / f"{exp}/summary_broken_words_v2.csv"):
            src = data[exp] if w["tau"] == "1.5" else at20[exp]
            c = [r for r in src if r["setting"] == w["setting"] and r["lang"] == w["lang"]]
            mine = (
                len(c),
                sum(r["bw_words"] for r in c),
                sum(r["bw_non_word"] for r in c),
                sum(r["bw_splice"] for r in c),
                sum(r["bw_duplicate"] for r in c),
            )
            theirs = tuple(
                int(w[x]) for x in ("n_samples", "n_words", "n_non_word", "n_splice", "n_duplicate")
            )
            n += 1
            if mine != theirs:
                bad += 1
                log.append(
                    f"  - DIFF summary {exp} {w['setting']} {w['lang']} tau {w['tau']}: mine {mine}, worker {theirs}"
                )
    log.append(
        f"- Checkpoint 3 counts (n_samples, n_words, n_non_word, n_splice, n_duplicate) vs results/cp3-*/summary_broken_words_v2.csv, tau 1.5 and 2.0: {n} cells, {bad} differ."
    )
    # 2. the worker's hand arithmetic (no exclusion), per benchmark, union and Qwen
    hand = parse_result((CK / "RESULT.md").read_text(encoding="utf-8"))
    n = bad = 0
    for (b, name, lang, tau), want in sorted(hand.items()):
        key = RESULT_NAME[name]
        benches = ("mgsm", "ifeval") if b == "union" else (b,)
        got_wb = got_w = 0
        for bb in benches:
            rs = (
                cell_rows(data if tau == 1.5 else at20, key, bb)
                if tau == 1.5 or key in ("opw-k4", "opw-k8", "rp-k4", "rp-k8", "pard", "qwen")
                else None
            )
            if rs is None:
                continue
            wb, w = counts(rs, lang)
            got_wb, got_w = got_wb + wb, got_w + w
        got = (got_wb, got_w if want[1] is not None else None)
        n += 1
        if got != want:
            bad += 1
            log.append(f"  - DIFF RESULT.md {b} {name} {lang} tau {tau}: mine {got}, worker {want}")
    log.append(
        f"- Word breaks / words without the exclusion vs the worker's hand arithmetic in RESULT.md (MGSM, IFEval, their union and Qwen's table, tau 1.5 and 2.0): {n} cells, {bad} differ."
    )
    # 3. scores vs the committed score tables
    want = {}
    for path in (T / "scores.csv", CK1 / "tables/main/scores.csv", CK2 / "tables/scores.csv"):
        for w in rows(path):
            want[(w["experiment"], w["setting"], w["lang"])] = w
    n = bad = 0
    for c in cells:
        w = want[(c["experiment"], c["setting"], c["lang"])]
        cols = (
            ("score",) if c["family"] == "LLaDA" else ("score", "score_ci95_low", "score_ci95_high")
        )
        ref = {"score": "score", "score_ci95_low": "ci95_low", "score_ci95_high": "ci95_high"}
        n += 1
        if any(abs(c[x] - float(w[ref[x]])) > 1e-12 for x in cols) or c["n_items_score"] != int(
            w["n_items"]
        ):
            bad += 1
            log.append(f"  - DIFF score {c['experiment']} {c['setting']} {c['lang']}")
    log.append(
        f"- Task scores and CI95 (table37.quality_scores, {N_BOOT:,}, seed {SEED}) vs checkpoint-3/tables/scores.csv, checkpoint-1/tables/main/scores.csv and checkpoint-2/tables/scores.csv: {n} cells, {bad} differ."
    )
    # 4. reference cells vs checkpoint 1 and 2 committed tables
    n = bad = 0
    desc = {
        "k1-b16": CK1 / "tables/table37_descriptive.csv",
        "k4-b16": CK1 / "tables/table37_descriptive.csv",
        "k2-b16": CK1 / "tables/ksweep-k2/table37_descriptive.csv",
        "k8-b16": CK1 / "tables/ksweep-k8/table37_descriptive.csv",
    }
    t42 = {(w["scope"], w["setting"], w["lang"]): w for w in rows(CK1 / "tables/table42.csv")}
    cost = {
        (w["scope"], w["setting"], w["lang"]): w for w in rows(CK1 / "plots/data/cost_per_cell.csv")
    }
    con = rows(CK2 / "plots/data/contrasts.csv")
    t38 = {(w["scope"], w["setting"], w["lang"]): w for w in rows(CK2 / "tables/table38.csv")}
    llsum = {}
    for b in ("mgsm", "flores"):
        for w in rows(R / f"cp1-llada-{b}/summary_broken_words_v2.csv"):
            if w["tau"] == "1.5":
                llsum[(b, w["setting"], w["lang"])] = w
    close = lambda a, b_, rel=1e-5: (
        abs(float(a) - float(b_)) <= max(1e-9, rel * max(abs(float(a)), abs(float(b_))))
    )
    for c in cells:
        b, s, lang, fam = c["benchmark"], c["setting"], c["lang"], c["family"]
        checks = []
        if c["experiment"].startswith("cp1-main"):
            if s in desc:
                d = next(
                    w
                    for w in rows(desc[s])
                    if w["scope"] == b and w["setting"] == s and w["lang"] == lang
                )
                checks += [(c["words"], d["words"], 0), (c["word_breaks"], d["word_break"], 0)]
            else:
                checks.append((c["wb_per_100"], t42[(b, s, lang)]["word_breaks_per_100"], 1e-5))
            checks.append((c["fwd_per_word"], cost[(b, s, lang)]["gen_forwards_per_word"], 1e-5))
        elif c["experiment"].startswith("cp2-arms"):
            v = next(
                w
                for w in con
                if w["a"] == s
                and w["outcome"] == "word_breaks_per_100"
                and w["tau"] == "1.5"
                and w["scope"] == b
                and w["lang"] == lang
            )
            checks += [
                (c["wb_per_100"], v["value_a"], 1e-5),
                (c["fwd_per_word"], t38[(b, s, lang)]["gen_forwards_per_word"], 1e-5),
            ]
        elif fam == "LLaDA":
            w = llsum[(b, s, lang)]
            checks += [
                (c["word_breaks"], int(w["n_non_word"]) + int(w["n_splice"]), 0),
                (c["words"], w["n_words"], 0),
            ]
        for mine, theirs, rel in checks:
            n += 1
            if (rel == 0 and int(mine) != int(theirs)) or (rel and not close(mine, theirs, rel)):
                bad += 1
                log.append(f"  - DIFF reference {c['experiment']} {s} {lang}: {mine} vs {theirs}")
    log.append(
        f"- Reference cells vs committed tables: checkpoint 1 word breaks with the exclusion (table37_descriptive, ksweep-k2/k8, table42) and forwards per word (plots/data/cost_per_cell.csv); checkpoint 2 arms (plots/data/contrasts.csv value_a, tables/table38.csv forwards per word); LLaDA counts vs results/cp1-llada-*/summary_broken_words_v2.csv: {n} checks, {bad} differ."
    )
    # 5. same item ids across the compared Fast-dLLM v2 and Qwen cells
    n = bad = 0
    for b in ("mgsm", "ifeval", "flores"):
        for lang in LANGS:
            ids = {}
            for key, spec in CELLS.items():
                if spec[0] == "LLaDA" or b not in BENCH_OF[spec[3]]:
                    continue
                ids[key] = sorted(
                    r["item_id"] for r in cell_rows(data, key, b) if r["lang"] == lang
                )
            ref = ids["co-k1"]
            for key, v in ids.items():
                n += 1
                if v != ref:
                    bad += 1
                    log.append(f"  - DIFF item ids {b} {lang} {key}")
        log.append(
            f"- Item ids, {BN[b]}: the same {len(ref)} ids per language in every Fast-dLLM v2 and Qwen cell ({len(ids)} cells)."
        )
    if bad:
        raise SystemExit("item ids differ across cells")
    # 6. tokens per reveal forward vs summary.csv (both languages together)
    n = bad = 0
    for exp in (
        "cp3-dllm-mgsm",
        "cp3-dllm-ifeval",
        "cp3-ar-mgsm",
        "cp3-ar-ifeval",
        "cp3-ar-flores",
    ):
        for w in rows(R / f"{exp}/summary.csv"):
            sub = [r for r in data[exp] if r["setting"] == w["setting"]]
            a = sum(r["n_content"] for r in sub) / sum(r["n_content_fwds"] for r in sub)
            n += 1
            if abs(a - float(w["kept_tokens_per_reveal_fwd"])) > 1e-4:
                bad += 1
                log.append(
                    f"  - DIFF tokens per reveal forward {exp} {w['setting']}: {a:.5f} vs {w['kept_tokens_per_reveal_fwd']}"
                )
    log.append(
        f"- Tokens per reveal forward (n_content / n_content_fwds, both languages) vs kept_tokens_per_reveal_fwd of results/cp3-*/summary.csv: {n} cells, {bad} differ (tolerance 1e-4)."
    )
    _ = T37


# --------------------------------------------------------------------------------------------- tables
def fmt_ci(v, lo, hi, d=2, scale=1.0):
    f = lambda x: f"{scale * x:.{d}f}"
    return f"{f(v)} [{f(lo)}, {f(hi)}]"


def derive_table39(cells):
    keys = ("qwen", "co-k1", "tau")
    out, md = [], []
    for b in ("mgsm", "ifeval", "flores"):
        for key in keys:
            for lang in LANGS:
                c = next(
                    x
                    for x in cells
                    if x["benchmark"] == b and x["cell"] == key and x["lang"] == lang
                )
                out.append(
                    {
                        k: c[k]
                        for k in (
                            "benchmark",
                            "cell",
                            "label",
                            "model",
                            "experiment",
                            "setting",
                            "lang",
                            "n_items",
                            "score",
                            "score_ci95_low",
                            "score_ci95_high",
                            "score_metric",
                            "words",
                            "word_breaks",
                            "wb_per_100",
                            "wb_ci95_low",
                            "wb_ci95_high",
                            "fwd_per_word",
                        )
                    }
                )
    write_csv(T / "table39.csv", out)
    md.append("# Table 39: the AR anchor (checkpoint 3, descriptive)\n")
    md.append(
        "Qwen2.5-7B-Instruct (HF generate, greedy, batch 16, bf16), with Fast-dLLM v2 top-k k = 1 and threshold τ = 0.9 (checkpoint 1, Ciro's VM) for reference. Main items (MGSM 200, IFEval 491, FLORES+ 962 per language). "
        "Score: MGSM exact match and IFEval prompt-level strict in %, FLORES+ corpus chrF++; CI95 percentile bootstrap over items (10,000, seed 0; equal to the committed scores.csv). "
        "Word breaks per 100 words: (non_word + splice), det2, Zipf τ 1.5, IFEval response-language exclusion (28 pairs), CI95 percentile bootstrap over items (10,000, seed 0). "
        "The worker's RESULT.md gives Qwen's rates without the exclusion. Unvalidated metric. Generated by plots/make_plots.py. Not reviewed by a human.\n"
    )
    md.append(
        "| Benchmark | Cell | Score es [CI95] | Score en [CI95] | Word breaks/100 es [CI95] | Word breaks/100 en [CI95] |"
    )
    md.append("|---|---|---|---|---|---|")
    for b in ("mgsm", "ifeval", "flores"):
        for key in keys:
            ce = next(
                x for x in out if x["benchmark"] == b and x["cell"] == key and x["lang"] == "es"
            )
            cn = next(
                x for x in out if x["benchmark"] == b and x["cell"] == key and x["lang"] == "en"
            )
            sc = 100.0 if PCT[b] else 1.0
            d = 1 if PCT[b] else 2
            md.append(
                f"| {BN[b]} | {ce['label'].replace('0,9', '0.9')} | {fmt_ci(ce['score'], ce['score_ci95_low'], ce['score_ci95_high'], d, sc)} | {fmt_ci(cn['score'], cn['score_ci95_low'], cn['score_ci95_high'], d, sc)} | "
                f"{fmt_ci(ce['wb_per_100'], ce['wb_ci95_low'], ce['wb_ci95_high'])} | {fmt_ci(cn['wb_per_100'], cn['wb_ci95_low'], cn['wb_ci95_high'])} |"
            )
    (T / "table39.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return out


def relabel(rs, b):
    shas = {r["dataset_sha"] for r in rs}
    conds = {r["prompt_condition"] for r in rs}
    assert len(shas) == 1 and len(conds) == 1, (b, shas, conds)
    return [{**r, "source_experiment": r["experiment"], "experiment": f"cp3-pard-{b}"} for r in rs]


def contrast(rs, stats, metric, a, b_, lang, scope):
    from dllm_planners.analysis import contrasts as C
    from dllm_planners.analysis import items as I

    where = lambda r: (
        r["lang"] == lang
        and r["setting"] in (a, b_)
        and (scope == "pooled" or r["benchmark"] == scope)
    )
    if scope == "pooled":
        out, strata, dropped = I.contrast_rows_pooled(rs, stats, where=where)
    else:
        (out, dropped), strata = I.contrast_rows(rs, stats, where=where), None
    assert dropped == 0, (stats, lang, scope, dropped)
    ca, cb = (V2, a, lang), (V2, b_, lang)
    res = C.bootstrap_contrast(
        out, {ca: 1.0, cb: -1.0}, metric, n_resamples=N_BOOT, seed=SEED, strata=strata, strict=True
    )
    return res, ca, cb


def derive_pard(data, at20, log):
    """PARD (ptau0.9-b16) minus threshold tau = 0.9 (tau0.9-b16, checkpoint 1), paired over item pairs."""
    from dllm_planners.analysis import contrasts as C
    from dllm_planners.analysis import table37 as T37

    a, b_ = "ptau0.9-b16", "tau0.9-b16"
    raw, prep = [], {}
    for tau, src in ((1.5, data), (2.0, at20)):
        rs = []
        for b in ("mgsm", "ifeval"):
            part = [r for r in src[f"cp3-dllm-{b}"] if r["setting"] == a] + [
                r for r in src[f"cp1-main-{b}"] if r["setting"] == b_
            ]
            rs += relabel(part, b)
            if tau == 1.5:
                raw += relabel(part, b)
        prep[tau], _ = T37._prepare(rs, "word_break")
    out = []
    for lang in LANGS:
        for tau in (1.5, 2.0):
            for scope in ("pooled", "mgsm", "ifeval"):
                res, ca, cb = contrast(
                    prep[tau], "word_break_per_100", C.broken_words_per_100(), a, b_, lang, scope
                )
                out.append(
                    {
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
        for scope in ("mgsm", "ifeval"):
            res, ca, cb = contrast(
                raw,
                "quality_primary",
                C.mean_metric("accuracy", scale=100.0, name="score_pp"),
                a,
                b_,
                lang,
                scope,
            )
            out.append(
                {
                    "outcome": "score_pp",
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
    write_csv(T / "pard_vs_threshold.csv", out)
    md = [
        "# PARD minus threshold τ = 0.9 (checkpoint 3, descriptive)\n",
        "Fast-dLLM v2 7B, batch 16: PARD = count rule threshold-prefix × co-reveal, τ = 0.9 (checkpoint 3, Franco's VM); reference = threshold τ = 0.9 × co-reveal (checkpoint 1, Ciro's VM; token identity across VMs not measured). "
        "Paired percentile bootstrap over item pairs (the same items in both cells), 10,000 resamples, seed 0; MGSM + IFEval stratified by benchmark. Word breaks per 100 words with the IFEval response-language exclusion (28 pairs); "
        "score in percentage points on all items (MGSM exact match, IFEval prompt-level strict). a = PARD, b = threshold τ = 0.9. No Holm, no label. Unvalidated metric. Generated by plots/make_plots.py. Not reviewed by a human.\n",
        "| Outcome | Zipf τ | Scope | Lang | a − b [CI95] | a | b | Pairs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in out:
        d = 3 if r["outcome"] == "word_breaks_per_100" else 2
        md.append(
            f"| {'word breaks/100' if r['outcome'] == 'word_breaks_per_100' else 'score (pp)'} | {r['tau']} | {BN[r['scope']]} | {r['lang']} | {r['estimate']:+.{d}f} [{r['ci95_low']:+.{d}f}, {r['ci95_high']:+.{d}f}] | {r['value_a']:.{d}f} | {r['value_b']:.{d}f} | {r['n_items']} |"
        )
    (T / "pard_vs_threshold.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log.append(
        f"- PARD minus threshold τ = 0.9: {len(out)} rows written to tables/pard_vs_threshold.csv (paired bootstrap over item pairs, {N_BOOT:,} resamples, seed {SEED}; pooled stratified by benchmark; strict: no item dropped; the cells share their dataset sha256 and prompt condition)."
    )


def word_rows(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if '"kind": "word"' in line:
                yield json.loads(line)


BIN_CELLS = ("co-k4", "opw-k4", "rp-k4", "co-k8", "opw-k8", "rp-k8", "tau", "pard")


def derive_bins(data, log):
    """Plot 34 per cell, stacked form: per cell and language (MGSM + IFEval), multi-token words split by the
    largest number of their pieces revealed in one forward; each bin's word breaks per 100 multi-token words of the cell."""
    from dllm_planners.analysis import table37 as T37

    excl, pair_of = set(), {}
    for rs in data.values():
        _, ex = T37.exclude_response_language(rs)
        excl |= {(r["benchmark"], e["pair"]) for e in ex for r in rs[:1]}
        pair_of.update({(r["benchmark"], r["item_id"]): r["pair"] for r in rs})
    agg = defaultdict(lambda: [0, 0])
    per_cell = Counter()
    for key in BIN_CELLS:
        prefix = CELLS[key][3]
        root = CP1 if prefix == "cp1-main" else ROWS
        for b in ("mgsm", "ifeval"):
            s = cell_setting(key, b)
            path = (
                root / f"results/{prefix}-{b}/metrics/broken_words@2/{prefix}-{b}-{V2}-{s}-s0.jsonl"
            )
            for d in word_rows(path):
                assert d["setting"] == s and d["tau"] == 1.5
                if (b, pair_of[(b, d["sample_id"])]) in excl or d["skip"] is not None:
                    continue
                wb = d["subtype"] in ("non_word", "splice")
                per_cell[(key, b, d["lang"])] += int(wb)
                if not d["multi_token"] or not d["reveal_fwds"]:
                    continue
                m = max(Counter(d["reveal_fwds"]).values())
                k = (key, d["lang"], "1" if m == 1 else "2" if m == 2 else "3+")
                agg[k][0] += 1
                agg[k][1] += int(wb)
    # word breaks from the per-word rows == items counts (exclusion applied)
    bad = 0
    for (key, b, lang), v in per_cell.items():
        kept, _ = T37.exclude_response_language(cell_rows(data, key, b))
        it = sum(T37.word_break_count(r) for r in kept if r["lang"] == lang)
        if it != v:
            bad += 1
            log.append(f"  - DIFF word rows vs items {key} {b} {lang}: {v} vs {it}")
    log.append(
        f"- Word breaks counted from the per-word jsonl rows vs items.csv (IFEval exclusion applied), {len(BIN_CELLS)} cells x 2 benchmarks x 2 languages: {len(per_cell)} cells, {bad} differ."
    )
    out = []
    for key in BIN_CELLS:
        for lang in LANGS:
            cell = {bn: agg.get((key, lang, bn), [0, 0]) for bn in ("1", "2", "3+")}
            tw, tb = sum(v[0] for v in cell.values()), sum(v[1] for v in cell.values())
            for bn, (w, br) in cell.items():
                if w:
                    out.append(
                        {
                            "cell": key,
                            "label": CELLS[key][2],
                            "lang": lang,
                            "bin": bn,
                            "n_multi_words": w,
                            "word_breaks": br,
                            "share_of_words": w / tw,
                            "contribution_per_100_multi": 100 * br / tw,
                            "wb_per_100_multi_in_bin": 100 * br / w,
                            "cell_multi_words": tw,
                            "cell_word_breaks": tb,
                        }
                    )
    write_csv(DATA / "breaks_by_bin.csv", out)
    log.append(
        f"- Plot 34 (stacked): {len(out)} rows written to plots/data/breaks_by_bin.csv (MGSM + IFEval multi-token words, IFEval exclusion, tau 1.5, skipped words out)."
    )


def derive():
    from dllm_planners.analysis import items as I

    log = [
        "# Derivation checks (written by make_plots.py)\n",
        f"Rows: checkpoint 3 and 2 per-item and per-word rows under {ROWS.name}/results (cp3-*, cp2-arms-*, cp1-llada-*); checkpoint 1 under {CP1.name}/results (cp1-main-*). Compared with the committed aggregates:\n",
    ]
    data = load()
    at20 = {}
    for exp in (
        "cp3-dllm-mgsm",
        "cp3-dllm-ifeval",
        "cp3-ar-mgsm",
        "cp3-ar-ifeval",
        "cp3-ar-flores",
    ):
        at20[exp] = I.rows_at_tau(data[exp], 2.0, results_root=ROWS / "results")
    for b in ("mgsm", "ifeval"):
        exp = f"cp1-main-{b}"
        at20[exp] = I.rows_at_tau(
            [r for r in data[exp] if r["setting"] == "tau0.9-b16"],
            2.0,
            results_root=CP1 / "results",
        )
    cells = derive_cells(data, log)
    check_all(data, at20, cells, log)
    derive_table39(cells)
    log.append(
        "- Table 39: tables/table39.{csv,md} from plots/data/cells.csv (Qwen, co-reveal k = 1 and threshold τ = 0.9 rows)."
    )
    derive_pard(data, at20, log)
    derive_bins(data, log)
    (DATA / "checks.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(log))


# =============================================================================================
# Stage 2: plot
# =============================================================================================
FAM_STYLE = {
    "co-reveal": dict(marker="o", ls="-"),
    "one-per-word": dict(marker="s", ls="--"),
    "random-paced": dict(marker="^", ls=":"),
    "no-adjacent-pair": dict(marker="D", ls=""),
    "shifted-boundary": dict(marker="v", ls=""),
    "threshold": dict(marker="*", ls=""),
    "PARD": dict(marker="p", ls=""),
    "LLaDA": dict(marker="h", ls=""),
    "Qwen2.5-7B (AR)": dict(marker="X", ls=""),
}


def num(v):
    return None if v in ("", None) else float(v)


def load_cells():
    out = []
    for r in rows(DATA / "cells.csv"):
        r = dict(r)
        for c in (
            "fwd_per_word",
            "wb_per_100",
            "wb_ci95_low",
            "wb_ci95_high",
            "score",
            "score_ci95_low",
            "score_ci95_high",
        ):
            r[c] = num(r[c])
        r["k"] = int(r["k"]) if r["k"] else None
        out.append(r)
    return out


def ys(c, what):
    if what == "wb":
        return c["wb_per_100"], c["wb_ci95_low"], c["wb_ci95_high"]
    sc = 100.0 if PCT[c["benchmark"]] else 1.0
    lo, hi = c["score_ci95_low"], c["score_ci95_high"]
    return (
        sc * c["score"],
        (sc * lo if lo is not None else None),
        (sc * hi if hi is not None else None),
    )


def symlog(ax, axis, lin=0.05, top=None):
    getattr(ax, f"set_{axis}scale")("symlog", linthresh=lin, linscale=0.4)
    ticks = [t for t in (0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if top is None or t <= top * 1.6]
    loc = getattr(ax, f"{axis}axis")
    loc.set_major_locator(FixedLocator(ticks))
    loc.set_minor_locator(NullLocator())
    loc.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


def plot33(cells):
    fig, axs = plt.subplots(2, 3, figsize=(16, 10.5))
    for j, b in enumerate(("mgsm", "ifeval", "flores")):
        for i, what in enumerate(("wb", "score")):
            ax = axs[i][j]
            sub = [c for c in cells if c["benchmark"] == b]
            for lang in LANGS:
                for fam, st in FAM_STYLE.items():
                    fc = sorted(
                        [c for c in sub if c["family"] == fam and c["lang"] == lang],
                        key=lambda c: c["k"] or 0,
                    )
                    if not fc:
                        continue
                    if st["ls"]:
                        ax.plot(
                            [c["fwd_per_word"] for c in fc],
                            [ys(c, what)[0] for c in fc],
                            ls=st["ls"],
                            color=COL[lang],
                            lw=1.2,
                            alpha=0.7,
                        )
                    for c in fc:
                        y, lo, hi = ys(c, what)
                        hollow = fam in ("LLaDA",)
                        ms = (
                            13
                            if fam in ("threshold",)
                            else 9
                            if fam in ("PARD", "Qwen2.5-7B (AR)", "LLaDA")
                            else 6.5
                        )
                        if lo is not None:
                            ax.errorbar(
                                c["fwd_per_word"],
                                y,
                                yerr=[[y - lo], [hi - y]],
                                fmt="none",
                                ecolor=COL[lang],
                                elinewidth=0.8,
                                capsize=2,
                                alpha=0.8,
                            )
                        ax.plot(
                            c["fwd_per_word"],
                            y,
                            marker=st["marker"],
                            ms=ms,
                            ls="",
                            color=COL[lang],
                            mfc="white" if hollow else COL[lang],
                            mec="black"
                            if fam in ("threshold", "PARD", "Qwen2.5-7B (AR)")
                            else COL[lang],
                            mew=0.7 if not hollow else 1.4,
                        )
                        if c["k"] and fam in ("co-reveal", "one-per-word", "random-paced", "LLaDA"):
                            ax.annotate(
                                str(c["k"]),
                                (c["fwd_per_word"], y),
                                xytext=(4, 3),
                                textcoords="offset points",
                                fontsize=7.5,
                                color=COL[lang],
                            )
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 0.7, 1, 2, 3, 5]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
            if what == "wb":
                top = max(c["wb_ci95_high"] or c["wb_per_100"] for c in sub)
                symlog(ax, "y", top=top)
                ax.set_ylim(-0.004, top * 1.5)
                ax.set_ylabel("word breaks per 100 words")
                ax.set_title(
                    BN[b] + (" (solo co-reveal, τ = 0,9, LLaDA y Qwen)" if b == "flores" else ""),
                    fontsize=12,
                )
            else:
                ax.set_ylabel(YLAB[b])
            ax.set_xlabel("forwards (decode + commit) per output word (log)")
            ax.grid(alpha=0.3)
    handles = [
        plt.Line2D(
            [],
            [],
            color="gray",
            marker=st["marker"],
            ls=st["ls"] or "",
            ms=8,
            mfc="white" if f == "LLaDA" else "gray",
            label={
                "co-reveal": "co-reveal k = 1, 2, 4, 8",
                "one-per-word": "one-per-word k = 2, 4, 8",
                "random-paced": "random-paced k = 2, 4, 8",
                "no-adjacent-pair": "no-adjacent-pair k = 2",
                "shifted-boundary": "shifted-boundary k = 2",
                "threshold": "threshold τ = 0,9",
                "PARD": "PARD τ = 0,9",
                "LLaDA": "LLaDA-8B k = 1, 4 (sin IC)",
                "Qwen2.5-7B (AR)": "Qwen2.5-7B AR",
            }[f],
        )
        for f, st in FAM_STYLE.items()
    ]
    handles += [
        plt.Line2D([], [], color=ES, lw=5, label="español"),
        plt.Line2D([], [], color=EN, lw=5, label="inglés"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=9.5, frameon=False)
    footer(
        fig,
        "Plot 33. x: (decode + commit) forwards / output words over all items (prefill out; Qwen: one forward per generated token; LLaDA: forwards counted in its loop, results/cp1-llada-*/items.csv). "
        "Top row: word breaks (symmetric-log y, linear on [0, 0.05]); bottom row: score on all items (MGSM exact match and IFEval prompt-level strict in %, FLORES+ corpus chrF++). "
        "Bars: CI95, percentile bootstrap over the cell's items, 10,000 resamples, seed 0 (word breaks as a ratio of sums). Small numbers: k. Source: plots/data/cells.csv.",
    )
    save(fig, "plot33-frontier.png", bottom=0.08, top=0.93)


def wb_vs_score(cells):
    keys = ("co-k4", "opw-k4", "rp-k4", "co-k8", "opw-k8", "rp-k8", "tau", "pard", "qwen")
    mk = {
        "co-k4": "o",
        "opw-k4": "s",
        "rp-k4": "^",
        "co-k8": "o",
        "opw-k8": "s",
        "rp-k8": "^",
        "tau": "*",
        "pard": "p",
        "qwen": "X",
    }
    hollow = {"co-k4", "co-k8", "tau"}
    fig, axs = plt.subplots(2, 1, figsize=(10, 11))
    for ax, b in zip(axs, ("mgsm", "ifeval"), strict=True):
        sub = [c for c in cells if c["benchmark"] == b and c["cell"] in keys]
        for c in sub:
            y, lo, hi = ys(c, "score")
            x = c["wb_per_100"]
            size = (
                13
                if c["cell"] == "tau"
                else 9
                if c["cell"] in ("pard", "qwen")
                else 7.5
                if c["k"] == 8
                else 7.5
            )
            ax.errorbar(
                x,
                y,
                xerr=[[x - c["wb_ci95_low"]], [c["wb_ci95_high"] - x]],
                yerr=[[y - lo], [hi - y]],
                fmt=mk[c["cell"]],
                ms=size,
                color=COL[c["lang"]],
                mfc="white" if c["cell"] in hollow else COL[c["lang"]],
                mec=COL[c["lang"]] if c["cell"] not in ("pard", "qwen") else "black",
                mew=1.2,
                elinewidth=0.8,
                capsize=2.5,
            )
            if c["k"]:
                ax.annotate(
                    f"k={c['k']}",
                    (x, y),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=8,
                    color=COL[c["lang"]],
                )
        symlog(ax, "x", top=max(c["wb_ci95_high"] for c in sub))
        ax.set_title(BN[b], fontsize=13)
        ax.set_xlabel("word breaks per 100 words (eje simétrico-logarítmico)")
        ax.set_ylabel(YLAB[b])
        ax.grid(alpha=0.3)
    handles = [
        plt.Line2D(
            [],
            [],
            color="gray",
            marker="o",
            mfc="white",
            ls="",
            ms=8,
            label="co-reveal k = 4, 8 (checkpoint 1)",
        ),
        plt.Line2D([], [], color="gray", marker="s", ls="", ms=8, label="one-per-word k = 4, 8"),
        plt.Line2D([], [], color="gray", marker="^", ls="", ms=8, label="random-paced k = 4, 8"),
        plt.Line2D(
            [],
            [],
            color="gray",
            marker="*",
            mfc="white",
            ls="",
            ms=12,
            label="threshold τ = 0,9 (checkpoint 1)",
        ),
        plt.Line2D(
            [], [], color="gray", marker="p", mec="black", ls="", ms=9, label="PARD τ = 0,9"
        ),
        plt.Line2D(
            [], [], color="gray", marker="X", mec="black", ls="", ms=9, label="Qwen2.5-7B AR"
        ),
        plt.Line2D([], [], color=ES, lw=5, label="español"),
        plt.Line2D([], [], color=EN, lw=5, label="inglés"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=10, frameon=False)
    footer(
        fig,
        "Word breaks vs score per cell. Scores on all items in %. CI95: percentile bootstrap over the cell's items, 10,000 resamples, seed 0 (word breaks as a ratio of sums). "
        "x axis symmetric-log: linear on [0, 0.05], log above, so values near 0 and CI bounds at 0 are drawn. Hollow markers: checkpoint 1 references. Source: plots/data/cells.csv.",
    )
    save(fig, "wb-vs-score.png", bottom=0.07, top=0.92)


def plot34():
    data = rows(DATA / "breaks_by_bin.csv")
    fig, ax = plt.subplots(figsize=(13, 6.6))
    x, ticks, labels = 0.0, [], []
    for key in BIN_CELLS:
        for lang in LANGS:
            cell = sorted(
                [r for r in data if r["cell"] == key and r["lang"] == lang], key=lambda r: r["bin"]
            )
            bottom = 0.0
            for r in cell:
                h = float(r["contribution_per_100_multi"])
                ax.bar(
                    x,
                    h,
                    0.8,
                    bottom=bottom,
                    color=SHADES[lang][("1", "2", "3+").index(r["bin"])],
                    edgecolor="white",
                    lw=0.6,
                )
                if h >= 2.2:
                    ax.text(
                        x,
                        bottom + h / 2,
                        f"{100 * float(r['share_of_words']):.0f} %",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if r["bin"] != "1" else "#333",
                    )
                bottom += h
            n = int(cell[0]["cell_multi_words"])
            ax.text(
                x,
                bottom + 0.6,
                f"{bottom:.1f}".replace(".", ",") + f"\nn = {n:,}".replace(",", "."),
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
            ticks.append(x)
            labels.append(lang)
            x += 0.9
        ax.text(
            x - 1.35,
            -0.075,
            CELLS[key][2].replace(" k =", "\nk =").replace(" τ", "\nτ"),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9.5,
            fontweight="bold",
        )
        x += 0.7
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("word breaks per 100 multi-token words")
    ax.set_ylim(
        0,
        max(float(r["cell_word_breaks"]) / float(r["cell_multi_words"]) * 100 for r in data) * 1.15,
    )
    labs = {
        "1": "1 pieza por forward (sin co-revelado)",
        "2": "2 piezas en un forward",
        "3+": "3 o más piezas en un forward",
    }
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=SHADES["es"][i], ec=SHADES["en"][i], lw=3) for i in range(3)
    ]
    fig.legend(
        handles,
        list(labs.values()),
        loc="upper right",
        ncol=3,
        fontsize=9,
        frameon=False,
        title="grupo (naranja es / azul en)",
        title_fontsize=9,
    )
    ax.set_title(
        "MGSM + IFEval, celdas del checkpoint 3 y sus referencias del checkpoint 1",
        loc="left",
        fontsize=12,
    )
    ax.grid(axis="y", alpha=0.3)
    footer(
        fig,
        "Plot 34, stacked form. Each bar: multi-token words of the cell (per-word rows of broken_words@2, skipped words out); segment = word breaks of the words whose largest number of pieces "
        "revealed in one forward is 1, 2 or 3+, per 100 multi-token words of the whole cell, so segments add up to the total (on top, with n) and a bin's area is its share of the cell's breakage. "
        "Number inside a segment: % of the cell's multi-token words in that bin. Observational: words revealed together also differ in length, position and confidence. "
        "co-reveal k = 4, 8 and threshold τ = 0.9 are checkpoint 1 cells. Source: plots/data/breaks_by_bin.csv.",
    )
    save(fig, "plot34-breaks-by-bin.png", bottom=0.14, top=0.9)


def plot():
    cells = load_cells()
    plot33(cells)
    wb_vs_score(cells)
    plot34()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    if ROWS and CP1:
        derive()
    plot()
