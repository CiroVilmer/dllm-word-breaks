# ruff: noqa: E501, B905, B007, E741
"""Checkpoint 1 plots 30, 31, 34, the table 37 forest plot, and tables 41 and 42 (2026-11-10).

Two stages, one script:
1. derive (only with --analysis-root): reads the per-item rows (`results/cp1-main-*/items.csv`)
   and per-word rows (`results/cp1-main-*/metrics/broken_words@2/*.jsonl`) of a CPU rescoring
   of the same Fast-dLLM v2 runs (detector det2, Zipf tau 1.5), checks them against the worker's
   committed aggregates, and writes small cell-level CSVs to plots/data/, plus
   tables/table41.{md,csv} and tables/table42.{md,csv}. Read-only on the analysis root.
2. plot: reads the committed worker tables, results/cp1-llada-*/ summaries and plots/data/,
   writes plots/*.png.

Run (from the repo root):
  uv run --no-project --with matplotlib python results/comparison-final/checkpoint-1/plots/make_plots.py results [--analysis-root <other worktree>]
"""

import csv
import json
import random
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
CK = R / "comparison-final" / "checkpoint-1"
T = CK / "tables"
OUT = CK / "plots"
DATA = OUT / "data"
DATA.mkdir(parents=True, exist_ok=True)

RUN_SHA = "b5d9364 (MGSM k = 1: 6276f06)"
BENCH = ("mgsm", "flores", "ifeval")
BNAME = {"mgsm": "MGSM", "flores": "FLORES+", "ifeval": "IFEval", "pooled": "pooled"}
SCORE_NAME = {"mgsm": "exact match", "flores": "corpus chrF++", "ifeval": "prompt-level strict"}
KS = (1, 2, 4, 8)
SETTINGS = ("k1-b16", "k2-b16", "k4-b16", "k8-b16", "tau0.9-b16")
LANGS = ("es", "en")
LLADA = {"mgsm": {1: "steps512", 4: "steps128"}, "flores": {1: "steps128", 4: "steps32"}}
N_BOOT = 10_000
LOOP_DUP_FRACTION = 0.15  # src/dllm_planners/analysis/table37.py
ES, EN = "#c2410c", "#1d4ed8"
COL = {"es": ES, "en": EN}
LNAME = {"es": "Spanish", "en": "English"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

BASE_FOOT = (
    "NVIDIA L4, bf16. Fast-dLLM v2 7B, global batch 16 (finished rows keep), greedy, top-k x co-reveal "
    "(k tokens per forward) or threshold tau = 0.9; LLaDA-8B-Instruct batch 1, top-k schedule "
    f"(steps = cap / k). Runs at commit {RUN_SHA}; results commit c42e19c. Measured, unvalidated "
    "metric (no human labels), not reviewed by a human."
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
            w.writerow({c: (f"{r[c]:.6g}" if isinstance(r[c], float) else r[c]) for c in cols})


def kof(setting):
    return int(setting[1:].split("-")[0]) if setting.startswith("k") else None


def chrf_f_score(sums, char_order=6, word_order=2, beta=2):
    """Copy of src/dllm_planners/analysis/contrasts.py chrf_f_score (sacrebleu 2.6.0 layout)."""
    sums = np.asarray(sums, dtype=np.float64)
    order = char_order + word_order
    hyp, ref, match = sums[:, 0 : 3 * order : 3], sums[:, 1 : 3 * order : 3], sums[:, 2::3]
    eff = (hyp > 0) & (ref > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(eff, match / hyp, 0.0)
        rec = np.where(eff, match / ref, 0.0)
    n_eff = eff.sum(axis=1)
    ap = np.where(n_eff > 0, prec.sum(axis=1) / np.maximum(n_eff, 1), 0.0)
    ar = np.where(n_eff > 0, rec.sum(axis=1) / np.maximum(n_eff, 1), 0.0)
    f = beta**2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ap + ar > 0, 100 * (1 + f) * ap * ar / (f * ap + ar), 0.0)


# =============================================================================================
# Stage 1: derive (needs the analysis worktree)
# =============================================================================================
INT_COLS = (
    "bw_words",
    "bw_non_word",
    "bw_splice",
    "bw_duplicate",
    "n_generated",
    "n_content",
    "nfe_gen",
    "nfe_decode",
    "nfe_commit",
    "nfe_prefill",
    "out_words",
    "nfe_to_last_content",
    "n_content_fwds",
)


def load_items():
    out = []
    for b in BENCH:
        for r in rows(ANALYSIS / f"results/cp1-main-{b}/items.csv"):
            assert (
                r["model"] == "fast-dllm-v2-7b"
                and r["bw_scorer"] == "broken_words@2"
                and r["bw_tau"] == "1.5"
            )
            for c in INT_COLS:
                r[c] = int(r[c]) if r[c] not in ("", None) else None
            r["wb"] = r["bw_non_word"] + r["bw_splice"]
            out.append(r)
    return out


def excluded_pairs(items):
    return {
        r["pair"]
        for r in items
        if r["benchmark"] == "ifeval" and r["ifeval_has_language_instr"] == "true"
    }


def usable(items, excl):
    return [r for r in items if r["pair"] not in excl and r["bw_words"] and r["bw_words"] > 0]


def boot_ratio(groups, rng):
    """Percentile 95% interval of sum(num) / sum(den) * 100 with items resampled within each
    group (strata = benchmarks for the pooled scope). groups: list of (num, den) arrays."""
    num = np.zeros(N_BOOT)
    den = np.zeros(N_BOOT)
    for a, d in groups:
        n = len(a)
        c = rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(np.float64)
        num += c @ a
        den += c @ d
    lo, hi = np.percentile(100 * num / den, [2.5, 97.5])
    return float(lo), float(hi)


def checks_descriptive(items, excl, log):
    """Recompute table37_descriptive (all four k) and compare with the worker's CSVs."""
    mine = {}
    use = usable(items, excl)
    for scope in ("pooled", *BENCH):
        part = [r for r in use if scope == "pooled" or r["benchmark"] == scope]
        for s in SETTINGS:
            for lang in LANGS:
                cell = [r for r in part if r["setting"] == s and r["lang"] == lang]
                mine[(scope, s, lang)] = (
                    len(cell),
                    sum(r["bw_words"] for r in cell),
                    sum(r["wb"] for r in cell),
                    sum(r["bw_duplicate"] for r in cell),
                    sum(1 for r in cell if r["bw_duplicate"] >= LOOP_DUP_FRACTION * r["bw_words"]),
                )
    worker = {}
    for sub in ("", "ksweep-k2/", "ksweep-k8/"):
        for w in rows(T / f"{sub}table37_descriptive.csv"):
            worker[(w["scope"], w["setting"], w["lang"])] = tuple(
                int(w[c]) for c in ("n_samples", "words", "word_break", "duplicate", "loop_samples")
            )
    bad = [(k, mine[k], v) for k, v in worker.items() if mine[k] != v]
    log.append(
        f"- Word-break descriptive cells (n_samples, words, word_break, duplicate, loop_samples), k = 1, 2, 4, 8, 4 scopes x 2 languages: {len(worker)} cells compared with tables/table37_descriptive.csv and tables/ksweep-k{{2,8}}/, {len(bad)} differ."
    )
    for k, a, b in bad:
        log.append(f"  - DIFF {k}: mine {a}, worker {b}")
    return mine


def checks_summary(items, log):
    """tau = 0.9 (and every cell): counts without exclusion vs results/cp1-main-*/summary_broken_words_v2.csv."""
    n_bad = n = 0
    for b in BENCH:
        for w in rows(R / f"cp1-main-{b}/summary_broken_words_v2.csv"):
            if w["tau"] != "1.5":
                continue
            cell = [
                r
                for r in items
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
                    f"  - DIFF summary {b} {w['setting']} {w['lang']}: mine {mine}, worker {theirs}"
                )
    log.append(
        f"- Per-cell counts without exclusion (n_samples, n_words, n_non_word, n_splice, n_duplicate) vs results/cp1-main-*/summary_broken_words_v2.csv at tau 1.5: {n} cells, {n_bad} differ."
    )


def score_values(cell, b):
    if b == "flores":
        return np.array([json.loads(r["chrf_stats"]) for r in cell], dtype=np.float64)
    return np.array([float(r["quality_primary"]) for r in cell], dtype=np.float64)


def score_of(vals, b):
    return (
        float(chrf_f_score(vals.sum(axis=0, keepdims=True))[0])
        if b == "flores"
        else float(vals.mean())
    )


def derive_scores(items, log, rng):
    """Score per cell (check vs tables/main/scores.csv) and score(s) / score(k=1) with a paired
    item bootstrap (same resampled items in both settings), 10,000 resamples, seed 0."""
    worker = {
        (w["experiment"].split("-")[-1], w["setting"], w["lang"]): float(w["score"])
        for w in rows(T / "main/scores.csv")
        if w["experiment"].startswith("cp1-main")
    }
    out, n_bad = [], 0
    for b in BENCH:
        for lang in LANGS:
            base = sorted(
                (
                    r
                    for r in items
                    if r["benchmark"] == b and r["lang"] == lang and r["setting"] == "k1-b16"
                ),
                key=lambda r: r["item_id"],
            )
            ids = [r["item_id"] for r in base]
            v1 = score_values(base, b)
            s1 = score_of(v1, b)
            n = len(ids)
            for s in SETTINGS:
                cell = {
                    r["item_id"]: r
                    for r in items
                    if r["benchmark"] == b and r["lang"] == lang and r["setting"] == s
                }
                assert sorted(cell) == ids
                vs = score_values([cell[i] for i in ids], b)
                sc = score_of(vs, b)
                if abs(sc - worker[(b, s, lang)]) > 1e-9:
                    n_bad += 1
                    log.append(
                        f"  - DIFF score {b} {s} {lang}: mine {sc}, worker {worker[(b, s, lang)]}"
                    )
                c = rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(np.float64)
                if b == "flores":
                    num, den = chrf_f_score(c @ vs), chrf_f_score(c @ v1)
                else:
                    num, den = c @ vs / n, c @ v1 / n
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel = num / den
                rel = rel[np.isfinite(rel)]
                lo, hi = np.percentile(rel, [2.5, 97.5])
                out.append(
                    {
                        "benchmark": b,
                        "setting": s,
                        "lang": lang,
                        "n_items": n,
                        "score": sc,
                        "score_k1": s1,
                        "relative": sc / s1,
                        "rel_ci95_low": float(lo),
                        "rel_ci95_high": float(hi),
                        "n_finite_resamples": int(len(rel)),
                    }
                )
    log.append(
        f"- Task scores, 15 settings x 2 languages: compared with tables/main/scores.csv, {n_bad} differ."
    )
    write_csv(DATA / "score_relative.csv", out)


def derive_word_breaks(items, excl, rng, log):
    use = usable(items, excl)
    out = []
    for scope in ("pooled", *BENCH):
        for s in SETTINGS:
            for lang in LANGS:
                groups, cells = [], []
                for b in BENCH if scope == "pooled" else (scope,):
                    cell = [
                        r
                        for r in use
                        if r["benchmark"] == b and r["setting"] == s and r["lang"] == lang
                    ]
                    cells += cell
                    groups.append(
                        (
                            np.array([r["wb"] for r in cell], float),
                            np.array([r["bw_words"] for r in cell], float),
                        )
                    )
                words = sum(r["bw_words"] for r in cells)
                lo, hi = boot_ratio(groups, rng)
                out.append(
                    {
                        "scope": scope,
                        "setting": s,
                        "lang": lang,
                        "n_samples": len(cells),
                        "words": words,
                        "word_break": sum(r["wb"] for r in cells),
                        "word_break_per_100": 100 * sum(r["wb"] for r in cells) / words,
                        "wb_ci95_low": lo,
                        "wb_ci95_high": hi,
                        "repetition_per_100": 100 * sum(r["bw_duplicate"] for r in cells) / words,
                        "loop_sample_rate": sum(
                            1
                            for r in cells
                            if r["bw_duplicate"] >= LOOP_DUP_FRACTION * r["bw_words"]
                        )
                        / len(cells),
                    }
                )
    write_csv(DATA / "word_breaks_per_cell.csv", out)
    # tau = 0.9 without the exclusion: the worker's hand-arithmetic rows in RESULT.md
    noex = []
    for scope in ("pooled", *BENCH):
        for lang in LANGS:
            cell = [
                r
                for r in items
                if r["setting"] == "tau0.9-b16"
                and r["lang"] == lang
                and (scope == "pooled" or r["benchmark"] == scope)
            ]
            noex.append(
                {
                    "scope": scope,
                    "lang": lang,
                    "word_break": sum(r["wb"] for r in cell),
                    "words": sum(r["bw_words"] for r in cell),
                }
            )
    write_csv(DATA / "tau09_no_exclusion.csv", noex)
    hand = {
        ("mgsm", "es"): (217, 24847),
        ("mgsm", "en"): (7, 26078),
        ("flores", "es"): (577, 23469),
        ("flores", "en"): (41, 24939),
        ("ifeval", "es"): (5442, 134780),
        ("ifeval", "en"): (847, 129932),
        ("pooled", "es"): (6236, 183096),
        ("pooled", "en"): (895, 180949),
    }
    bad = [r for r in noex if hand[(r["scope"], r["lang"])] != (r["word_break"], r["words"])]
    log.append(
        f"- tau = 0.9 word breaks / words without the exclusion vs the worker's hand arithmetic in RESULT.md: 8 cells, {len(bad)} differ."
    )


def derive_cost(items, log):
    out = []
    for scope in ("pooled", *BENCH):
        for s in SETTINGS:
            for lang in LANGS:
                sub = [
                    r
                    for r in items
                    if (scope == "pooled" or r["benchmark"] == scope)
                    and r["setting"] == s
                    and r["lang"] == lang
                ]
                ok = [r for r in sub if r["nfe_to_last_content"]]
                out.append(
                    {
                        "scope": scope,
                        "setting": s,
                        "lang": lang,
                        "n_items": len(sub),
                        "tokens_generated": sum(r["n_generated"] for r in sub),
                        "content_tokens": sum(r["n_content"] for r in sub),
                        "gen_forwards": sum(r["nfe_gen"] for r in sub),
                        "out_words": sum(r["out_words"] for r in sub),
                        "tokens_per_reveal_forward": sum(r["n_content"] for r in sub)
                        / sum(r["n_content_fwds"] for r in sub),
                        "tokens_per_forward_content": sum(r["n_content"] for r in ok)
                        / sum(r["nfe_to_last_content"] for r in ok),
                        "tokens_per_forward_generated": sum(r["n_generated"] for r in sub)
                        / sum(r["nfe_gen"] for r in sub),
                        "gen_forwards_per_word": sum(r["nfe_gen"] for r in sub)
                        / sum(r["out_words"] for r in sub),
                        "prefill_forwards": sum(r["nfe_prefill"] for r in sub),
                        "items_without_content": len(sub) - len(ok),
                    }
                )
    write_csv(DATA / "cost_per_cell.csv", out)
    n_bad = 0
    for b in BENCH:
        for w in rows(R / f"cp1-main-{b}/summary.csv"):
            sub = [r for r in items if r["benchmark"] == b and r["setting"] == w["setting"]]
            a = sum(r["n_content"] for r in sub) / sum(r["n_content_fwds"] for r in sub)
            g = sum(r["n_generated"] for r in sub) / sum(r["nfe_decode"] for r in sub)
            if (
                abs(a - float(w["kept_tokens_per_reveal_fwd"])) > 1e-4
                or abs(g - float(w["generated_tokens_per_decode_nfe"])) > 1e-4
            ):
                n_bad += 1
                log.append(
                    f"  - DIFF tokens per forward {b} {w['setting']}: mine {a:.5f} / {g:.5f}, worker {w['kept_tokens_per_reveal_fwd']} / {w['generated_tokens_per_decode_nfe']}"
                )
    log.append(
        f"- Tokens per forward (both languages together): n_content / n_content_fwds and n_generated / nfe_decode vs kept_tokens_per_reveal_fwd and generated_tokens_per_decode_nfe of results/cp1-main-*/summary.csv: 15 cells, {n_bad} differ (tolerance 1e-4)."
    )
    return out


def word_rows(b, s):
    path = (
        ANALYSIS
        / f"results/cp1-main-{b}/metrics/broken_words@2/cp1-main-{b}-fast-dllm-v2-7b-{s}-s0.jsonl"
    )
    with open(path, encoding="utf-8") as f:
        for line in f:
            if '"kind": "word"' in line:
                yield json.loads(line)


def derive_mechanism(items, excl, log, rng):
    """Plot 34 and table 41 from the per-word rows. For each scored multi-token word (skip null):
    m = the largest number of its pieces revealed in one forward (from reveal_fwds); bins 1, 2, 3+.
    Word break = subtype non_word or splice at tau 1.5. IFEval exclusion applied."""
    pair_of = {(r["benchmark"], r["item_id"]): r["pair"] for r in items}
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    examples = []
    per_cell = Counter()
    for b in BENCH:
        for s in SETTINGS:
            for d in word_rows(b, s):
                if pair_of[(b, d["sample_id"])] in excl or d["skip"] is not None:
                    continue
                wb = d["subtype"] in ("non_word", "splice")
                per_cell[(b, s, d["lang"])] += int(wb)
                if wb and s == "k4-b16":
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
    # check: word breaks from word rows == items counts (excluded pairs left out)
    n_bad = 0
    for (b, s, lang), v in per_cell.items():
        it = sum(
            r["wb"]
            for r in items
            if r["benchmark"] == b
            and r["setting"] == s
            and r["lang"] == lang
            and r["pair"] not in excl
        )
        if it != v:
            n_bad += 1
            log.append(f"  - DIFF word rows vs items {b} {s} {lang}: {v} vs {it}")
    log.append(
        f"- Word breaks counted from the per-word jsonl rows vs items.csv, per benchmark x setting x language: {len(per_cell)} cells, {n_bad} differ."
    )
    out = []
    for (s, lang, bn), samples in sorted(agg.items()):
        arr = np.array([[a, a + c] for a, c in samples.values()], dtype=float)  # [wb, words]
        n = len(arr)
        cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=2000).astype(np.float64)
        rep = 100 * (cnt @ arr[:, 0]) / (cnt @ arr[:, 1])
        lo, hi = np.percentile(rep, [2.5, 97.5])
        out.append(
            {
                "setting": s,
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
            f"- Table 41 pool, k = 4, {lang}: {len(pool)} word breaks (non_word + splice, IFEval exclusion applied); 6 drawn with random.Random(0).sample over the pool sorted by (benchmark, item_id, context, word)."
        )
    write_csv(T / "table41.csv", picked)
    md = [
        "# Table 41: qualitative examples of broken words (checkpoint 1, k = 4)",
        "",
        "Fast-dLLM v2 7B, top-k x co-reveal, k = 4, batch 16, greedy; main items of MGSM, FLORES+ and IFEval (IFEval response-language exclusion applied). "
        "Word break = detector det2 subtype `non_word` or `splice` at Zipf tau 1.5 (broken_words@2). Six per language, drawn with `random.Random(0).sample` from all k = 4 word breaks "
        "of that language, sorted by (benchmark, item_id, context, word). Generated by `plots/make_plots.py` from the per-word rows of a CPU rescoring of the same runs "
        "(`results/cp1-main-*/metrics/broken_words@2/*k4-b16*.jsonl`, not in git; the counts match the worker's, see plots/README.md). "
        "Pieces = the word's tokens; reveal forwards = the forward step that revealed each piece (equal numbers = revealed in the same forward). "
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


def derive_table42(cost, log):
    wb = {(r["scope"], r["setting"], r["lang"]): r for r in rows(DATA / "word_breaks_per_cell.csv")}
    sc = {
        (r["experiment"].split("-")[-1], r["setting"], r["lang"]): r
        for r in rows(T / "main/scores.csv")
        if r["experiment"].startswith("cp1-main")
    }
    co = {(r["scope"], r["setting"], r["lang"]): r for r in cost}
    out = []
    for scope in (*BENCH, "pooled"):
        for s in ("tau0.9-b16", "k1-b16", "k4-b16"):
            for lang in LANGS:
                w, c = wb[(scope, s, lang)], co[(scope, s, lang)]
                row = {
                    "scope": scope,
                    "setting": s,
                    "lang": lang,
                    "word_breaks_per_100": float(w["word_break_per_100"]),
                    "wb_ci95_low": float(w["wb_ci95_low"]),
                    "wb_ci95_high": float(w["wb_ci95_high"]),
                    "score": None,
                    "score_ci95_low": None,
                    "score_ci95_high": None,
                    "score_metric": "",
                    "tokens_per_forward": c["tokens_per_reveal_forward"],
                    "tokens_per_forward_to_last_content": c["tokens_per_forward_content"],
                    "gen_forwards_per_word": c["gen_forwards_per_word"],
                    "n_items": c["n_items"],
                }
                if scope != "pooled":
                    q = sc[(scope, s, lang)]
                    row.update(
                        score=float(q["score"]),
                        score_ci95_low=float(q["ci95_low"]),
                        score_ci95_high=float(q["ci95_high"]),
                        score_metric=SCORE_NAME[scope],
                    )
                out.append(row)
    write_csv(T / "table42.csv", out)

    def f(v, d=2):
        return "n/a" if v is None else f"{v:.{d}f}"

    md = [
        "# Table 42: the tau = 0.9 cell, Spanish vs English (checkpoint 1, descriptive)",
        "",
        "Fast-dLLM v2 7B, threshold tau = 0.9 x co-reveal, batch 16 (finished rows keep), greedy, main items (MGSM 200, FLORES+ 962, IFEval 491 per language), NVIDIA L4, bf16. "
        "k = 1 and k = 4 rows (top-k) are given for reference. Measured; descriptive (no test, no label); not reviewed by a human.",
        "",
        "- Word breaks per 100 words: (non_word + splice) / words, detector det2, Zipf tau 1.5, IFEval response-language exclusion applied (28 pairs), so the tau = 0.9 rows are comparable with table 37 "
        "(the worker's RESULT.md tau = 0.9 rows are without the exclusion). CI95: percentile bootstrap over items (strata = benchmarks for pooled), 10,000 resamples, seed 0. Unvalidated metric.",
        "- Score: from tables/main/scores.csv (worker; CI95 percentile bootstrap over items). No pooled score (the three metrics differ).",
        "- Tokens per forward: content tokens (before the first stop token) / distinct forwards that revealed a content token (n_content / n_content_fwds summed over items; "
        "per language; the same definition as `kept_tokens_per_reveal_fwd` in results/cp1-main-*/summary.csv, which pools both languages and matches). In brackets: content tokens / all forwards up to the "
        "one that revealed the last content token, commit forwards included (`tpf_content`). Forwards per output word: (decode + commit forwards) / output words (`nfe_gen_per_word`, prefill excluded). Forward counts are per row in a batch-16 run (counted in the loop, "
        "prefill excluded); they can depend on the batch (items.py docstring).",
        "",
        "| Scope | Setting | Word breaks/100 es [CI95] | en [CI95] | Score es [CI95] | Score en [CI95] | Tokens/forward es | en | Forwards/word es | en |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    by = {(r["scope"], r["setting"], r["lang"]): r for r in out}
    for scope in (*BENCH, "pooled"):
        for s in ("tau0.9-b16", "k1-b16", "k4-b16"):
            e, n = by[(scope, s, "es")], by[(scope, s, "en")]
            sd = 3 if scope != "flores" else 2
            sname = "tau = 0.9" if s.startswith("tau") else f"k = {kof(s)}"
            bold = "**" if s.startswith("tau") else ""
            md.append(
                f"| {bold}{BNAME[scope]}{bold} | {bold}{sname}{bold} | {f(e['word_breaks_per_100'])} [{f(e['wb_ci95_low'])}, {f(e['wb_ci95_high'])}] | {f(n['word_breaks_per_100'])} [{f(n['wb_ci95_low'])}, {f(n['wb_ci95_high'])}] | "
                + (
                    f"{f(e['score'], sd)} [{f(e['score_ci95_low'], sd)}, {f(e['score_ci95_high'], sd)}] | {f(n['score'], sd)} [{f(n['score_ci95_low'], sd)}, {f(n['score_ci95_high'], sd)}] | "
                    if e["score"] is not None
                    else "n/a | n/a | "
                )
                + f"{f(e['tokens_per_forward'])} ({f(e['tokens_per_forward_to_last_content'])}) | {f(n['tokens_per_forward'])} ({f(n['tokens_per_forward_to_last_content'])}) | {f(e['gen_forwards_per_word'])} | {f(n['gen_forwards_per_word'])} |"
            )
    md += [
        "",
        "Not computed: wall-clock time and FLOP-weighted cost of the tau = 0.9 cell (only forward counts are used here); a paired Spanish-minus-English contrast for tau = 0.9 (no planned test).",
    ]
    (T / "table42.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def derive():
    log = [
        "# Derivation checks (written by make_plots.py)",
        "",
        "Analysis root: per-item and per-word rows of a CPU rescoring (detector det2) of the checkpoint 1 Fast-dLLM v2 runs. Compared with the worker's committed aggregates:",
        "",
    ]
    rng = np.random.default_rng(0)
    items = load_items()
    excl = excluded_pairs(items)
    log.append(f"- IFEval response-language exclusion: {len(excl)} pairs (worker: 28).")
    checks_descriptive(items, excl, log)
    checks_summary(items, log)
    derive_scores(items, log, rng)
    derive_word_breaks(items, excl, rng, log)
    cost = derive_cost(items, log)
    ex = derive_mechanism(items, excl, log, rng)
    derive_table41(ex, log)
    derive_table42(cost, log)
    (DATA / "checks.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if ANALYSIS is not None:
    derive()

# =============================================================================================
# Stage 2: plots
# =============================================================================================
WB = {(r["scope"], r["setting"], r["lang"]): r for r in rows(DATA / "word_breaks_per_cell.csv")}
COST = {(r["scope"], r["setting"], r["lang"]): r for r in rows(DATA / "cost_per_cell.csv")}
DESC = {}
for sub in ("", "ksweep-k2/", "ksweep-k8/"):
    for w in rows(T / f"{sub}table37_descriptive.csv"):
        DESC[(w["scope"], w["setting"], w["lang"])] = w


def llada_wb(b, k, lang):
    for w in rows(R / f"cp1-llada-{b}/summary_broken_words_v2.csv"):
        if w["setting"] == LLADA[b][k] and w["lang"] == lang and w["tau"] == "1.5":
            return 100 * (int(w["n_non_word"]) + int(w["n_splice"])) / int(w["n_words"])
    raise KeyError((b, k, lang))


def xoff(lang):
    return 0.94 if lang == "es" else 1.06  # multiplicative offset on the log2 axis


# ---------- plot 30: word breaks vs k ----------
fig, axes = plt.subplots(1, 4, figsize=(13, 4.8), sharey=False)
for ax, scope in zip(axes, ("mgsm", "flores", "ifeval", "pooled")):
    for lang in LANGS:
        xs = np.array(KS, float) * xoff(lang)
        cells = [WB[(scope, f"k{k}-b16", lang)] for k in KS]
        y = np.array([float(c["word_break_per_100"]) for c in cells])
        lo = y - np.array([float(c["wb_ci95_low"]) for c in cells])
        hi = np.array([float(c["wb_ci95_high"]) for c in cells]) - y
        ax.errorbar(
            xs,
            y,
            yerr=[lo, hi],
            fmt="o-",
            color=COL[lang],
            capsize=2,
            ms=4,
            label=f"{LNAME[lang]}, Fast-dLLM v2 top-k",
        )
        t = WB[(scope, "tau0.9-b16", lang)]
        tx = float(COST[(scope, "tau0.9-b16", lang)]["tokens_per_reveal_forward"])
        ty = float(t["word_break_per_100"])
        ax.errorbar(
            [tx],
            [ty],
            yerr=[[ty - float(t["wb_ci95_low"])], [float(t["wb_ci95_high"]) - ty]],
            fmt="*",
            ms=11,
            color=COL[lang],
            mec="k",
            mew=0.5,
            capsize=2,
            label=f"{LNAME[lang]}, τ = 0.9 (x = realized tokens/forward)",
        )
        if scope in LLADA:
            ax.plot(
                [1 * xoff(lang), 4 * xoff(lang)],
                [llada_wb(scope, 1, lang), llada_wb(scope, 4, lang)],
                "D--",
                mfc="white",
                color=COL[lang],
                ms=6,
                lw=0.8,
                label=f"{LNAME[lang]}, LLaDA 8B (25% subset, B = 1, no CI)",
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlabel("k (tokens revealed per forward)")
    ax.set_title(BNAME[scope] + (" (word-weighted)" if scope == "pooled" else ""), fontsize=9)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("word breaks per 100 words\n(non_word + splice, det2, Zipf τ 1.5)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
footer(
    fig,
    "Main items (MGSM 200, FLORES+ 962, IFEval 491 pairs; IFEval response-language exclusion: 28 pairs). Bars: CI95, percentile bootstrap over items (pooled: stratified by benchmark), 10,000 resamples, seed 0. At k = 8, 77-80% of samples (pooled) are repetition loops and the word-break rate falls: see plot30-repetition-vs-k.png. LLaDA: hand arithmetic from results/cp1-llada-*/summary_broken_words_v2.csv, no exclusion needed. Sources: plots/data/word_breaks_per_cell.csv (point estimates = tables/table37_descriptive.csv, tables/ksweep-k{2,8}/), plots/data/cost_per_cell.csv.",
)
save(fig, "plot30-word-breaks-vs-k.png", bottom=0.1, top=0.86)
fig = None

# ---------- plot 30 companion: repetition and loop samples ----------
fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True)
for j, scope in enumerate(("mgsm", "flores", "ifeval", "pooled")):
    for lang in LANGS:
        xs = np.array(KS, float) * xoff(lang)
        cells = [DESC[(scope, f"k{k}-b16", lang)] for k in KS]
        axes[0][j].plot(
            xs,
            [float(c["repetition_per_100"]) for c in cells],
            "o-",
            color=COL[lang],
            label=LNAME[lang],
        )
        axes[1][j].plot(
            xs,
            [100 * float(c["loop_sample_rate"]) for c in cells],
            "o-",
            color=COL[lang],
            label=LNAME[lang],
        )
        axes[0][j].plot(
            xs,
            [float(c["word_break_per_100"]) for c in cells],
            "x:",
            color=COL[lang],
            alpha=0.7,
            label=f"{LNAME[lang]}, word breaks (for scale)",
        )
        t = WB[(scope, "tau0.9-b16", lang)]
        tx = float(COST[(scope, "tau0.9-b16", lang)]["tokens_per_reveal_forward"])
        axes[0][j].plot(
            [tx], [float(t["repetition_per_100"])], "*", ms=10, color=COL[lang], mec="k", mew=0.5
        )
        axes[1][j].plot(
            [tx],
            [100 * float(t["loop_sample_rate"])],
            "*",
            ms=10,
            color=COL[lang],
            mec="k",
            mew=0.5,
            label=f"{LNAME[lang]}, τ = 0.9",
        )
    axes[0][j].set_title(BNAME[scope], fontsize=9)
    axes[1][j].set_xscale("log", base=2)
    axes[1][j].set_xticks(KS, [str(k) for k in KS])
    axes[1][j].set_xlabel("k")
    axes[1][j].set_ylim(0, 100)
    for i in (0, 1):
        axes[i][j].grid(alpha=0.3)
axes[0][0].set_ylabel("duplicates per 100 words")
axes[1][0].set_ylabel("loop samples (%)\n(duplicates ≥ 15% of words)")
axes[0][0].legend(fontsize=6.5)
axes[1][0].legend(fontsize=6.5)
footer(
    fig,
    "Repetition = detector det2 `duplicate` words per 100 words; loop sample = a sample whose duplicates are ≥ 15% of its words (table37.LOOP_DUP_FRACTION). IFEval exclusion applied. Descriptive, no intervals. Reading [hypothesis]: at k = 8 the text is mostly repeated words, which the word-break metric does not count, so its drop at k = 8 is not less breakage. Sources: tables/table37_descriptive.csv, tables/ksweep-k{2,8}/table37_descriptive.csv; tau = 0.9 from plots/data/word_breaks_per_cell.csv.",
)
save(fig, "plot30-repetition-vs-k.png", bottom=0.09)

# ---------- plot 31: score relative to k = 1 ----------
SR = {(r["benchmark"], r["setting"], r["lang"]): r for r in rows(DATA / "score_relative.csv")}
LSC = {
    (r["experiment"].split("-")[-1], r["setting"], r["lang"]): float(r["score"])
    for r in rows(T / "main/scores.csv")
    if r["experiment"].startswith("cp1-llada")
}
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.8), sharey=True)
for ax, b in zip(axes, BENCH):
    for lang in LANGS:
        xs = np.array(KS, float) * xoff(lang)
        c = [SR[(b, f"k{k}-b16", lang)] for k in KS]
        y = np.array([float(r["relative"]) for r in c])
        ax.errorbar(
            xs,
            y,
            yerr=[
                y - np.array([float(r["rel_ci95_low"]) for r in c]),
                np.array([float(r["rel_ci95_high"]) for r in c]) - y,
            ],
            fmt="o-",
            color=COL[lang],
            capsize=2,
            ms=4,
            label=f"{LNAME[lang]}, Fast-dLLM v2 top-k",
        )
        t = SR[(b, "tau0.9-b16", lang)]
        tx = float(COST[(b, "tau0.9-b16", lang)]["tokens_per_reveal_forward"])
        ty = float(t["relative"])
        ax.errorbar(
            [tx],
            [ty],
            yerr=[[ty - float(t["rel_ci95_low"])], [float(t["rel_ci95_high"]) - ty]],
            fmt="*",
            ms=11,
            color=COL[lang],
            mec="k",
            mew=0.5,
            capsize=2,
            label=f"{LNAME[lang]}, τ = 0.9 (x = realized tokens/forward)",
        )
        if b in LLADA:
            r1 = LSC[(b, LLADA[b][1], lang)]
            ax.plot(
                [1 * xoff(lang), 4 * xoff(lang)],
                [1.0, LSC[(b, LLADA[b][4], lang)] / r1],
                "D--",
                mfc="white",
                color=COL[lang],
                ms=6,
                lw=0.8,
                label=f"{LNAME[lang]}, LLaDA 8B (25% subset, B = 1, no CI)",
            )
    ax.axhline(1, color="k", lw=0.7, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlabel("k (tokens revealed per forward)")
    ax.set_title(f"{BNAME[b]} ({SCORE_NAME[b]})", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.05, 1.15)
axes[0].set_ylabel("score / score at k = 1 (same model, language)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
for ax, b in zip(axes, BENCH):
    base = ", ".join(f"{lang} {float(SR[(b, 'k1-b16', lang)]['score']):.3g}" for lang in LANGS)
    lb = (
        f"; LLaDA {', '.join(f'{lang} {LSC[(b, LLADA[b][1], lang)]:.3g}' for lang in LANGS)}"
        if b in LLADA
        else ""
    )
    ax.text(
        0.98,
        0.02,
        f"k = 1 score: v2 {base}{lb}",
        transform=ax.transAxes,
        fontsize=6,
        ha="right",
        va="bottom",
        color="#333",
    )
footer(
    fig,
    "Descriptive, intervals only. CI95: percentile bootstrap of the ratio, the same resampled items in both settings (paired over items), 10,000 resamples, seed 0. MGSM exact match (flexible-extract), IFEval prompt-level strict, FLORES+ corpus chrF++ (first line). Scores equal tables/main/scores.csv. Sources: plots/data/score_relative.csv, tables/main/scores.csv (LLaDA).",
)
save(fig, "plot31-score-relative-vs-k.png", bottom=0.1, top=0.86)

# ---------- plot 34: mechanism ----------
MECH = {(r["setting"], r["lang"], r["bin"]): r for r in rows(DATA / "mechanism.csv")}
BINS = ("1", "2", "3+")
panels = (
    ("k4-b16", "k = 4 (table 37 setting)"),
    ("k2-b16", "k = 2 (contrast)"),
    ("tau0.9-b16", "τ = 0.9 (contrast)"),
)
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), sharey=True)
for ax, (s, title) in zip(axes, panels):
    for i, lang in enumerate(LANGS):
        xs = np.arange(3) + (i - 0.5) * 0.36
        cells = [MECH.get((s, lang, bn)) for bn in BINS]
        y = np.array([float(c["wb_per_100_multi"]) if c else np.nan for c in cells])
        lo = np.array([float(c["ci95_low"]) if c else np.nan for c in cells])
        hi = np.array([float(c["ci95_high"]) if c else np.nan for c in cells])
        ax.bar(
            xs,
            y,
            0.34,
            color=COL[lang],
            alpha=0.85,
            label=LNAME[lang],
            yerr=[y - lo, hi - y],
            capsize=2,
            error_kw={"lw": 0.8},
        )
        for x, c in zip(xs, cells):
            if c:
                ax.text(
                    x,
                    float(c["ci95_high"]) + 1.5,
                    f"n={int(c['n_multi_words']):,}",
                    rotation=90,
                    fontsize=5.5,
                    ha="center",
                    va="bottom",
                    color="#333",
                )
    ax.set_xticks(range(3), ["1 (no co-reveal)", "2", "3+"])
    ax.set_xlabel("max pieces of the word revealed in one forward")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3, axis="y")
axes[0].set_ylabel("word breaks per 100 multi-token words")
axes[0].legend(fontsize=7)
footer(
    fig,
    "Multi-token words scored by broken_words@2 (det2, Zipf τ 1.5; skipped words out), MGSM + FLORES+ + IFEval main items pooled, IFEval exclusion applied. Bin = the largest number of the word's tokens revealed in the same forward (from reveal_fwds). CI95: bootstrap over samples, 2,000 resamples, seed 0. Descriptive, observational: words revealed together differ in other ways (length, position, confidence), so this is not a causal estimate. n = words in the bin. Source: plots/data/mechanism.csv (from the per-word jsonl rows).",
)
save(fig, "plot34-mechanism.png", bottom=0.13)

# ---------- table 37 forest plot ----------
main = rows(T / "table37.csv")
tau2 = rows(T / "table37-tau2.0/table37.csv")
alls = rows(T / "table37-all/table37.csv")
entries = [("pooled (decision)", main[0], "k")] + [
    (f"  {BNAME[r['scope']]}", r, "#555") for r in main[1:]
]
entries += [
    ("sensitivity: Zipf τ 2.0, pooled", tau2[0], "#7c3aed"),
    ("sensitivity: all subtypes, no exclusion, pooled", alls[0], "#7c3aed"),
]
fig, ax = plt.subplots(figsize=(9.5, 4.0))
ax.axvspan(-1, 1, color="#999", alpha=0.25, label="margin ±1")
ax.axvline(0, color="k", lw=0.7)
for i, (name, r, c) in enumerate(entries):
    y = len(entries) - 1 - i
    est = float(r["estimate"])
    ax.plot([float(r["ci95_low"]), float(r["ci95_high"])], [y, y], color=c, lw=1.2)
    ax.plot(
        [float(r["ci90_low"]), float(r["ci90_high"])],
        [y, y],
        color=c,
        lw=4,
        alpha=0.6,
        solid_capstyle="butt",
    )
    ax.plot(est, y, "o", color=c, ms=6 if i == 0 else 4)
    ax.text(
        float(r["ci95_high"]) + 0.3,
        y,
        f"{est:+.2f} [{float(r['ci95_low']):+.2f}, {float(r['ci95_high']):+.2f}], n = {r['n_pairs']}"
        + (", label Yes (unvalidated)" if i == 0 else ""),
        va="center",
        fontsize=7,
    )
ax.set_yticks(range(len(entries)), [e[0] for e in reversed(entries)], fontsize=8)
ax.set_xlabel("rise in word breaks per 100 words, k = 1 → 4, Spanish minus English")
ax.set_xlim(-2, 30)
ax.plot([], [], color="#555", lw=4, alpha=0.6, label="90% CI")
ax.plot([], [], color="#555", lw=1.2, label="95% CI")
ax.legend(fontsize=7, loc="upper right")
ax.set_title(
    "Table 37: Spanish-minus-English rise in word breaks (Fast-dLLM v2, B = 16)", fontsize=9
)
footer(
    fig,
    "Paired bootstrap stratified by benchmark (es and en of an item resampled together), 10,000 resamples, seed 0. Per-benchmark rows are descriptive; only the pooled row carries the label (Yes; validation status: unvalidated in es and en). Sensitivities are not the decision. Sources: tables/table37.csv, tables/table37-tau2.0/table37.csv, tables/table37-all/table37.csv.",
)
save(fig, "table37-forest.png", bottom=0.12)
print("plots written to", OUT)
