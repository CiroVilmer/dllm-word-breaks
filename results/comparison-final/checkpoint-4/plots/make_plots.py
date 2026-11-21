# ruff: noqa: E501
"""Checkpoint 4 figures (preregistration §10, figures 1 to 5) and a few descriptive extras
(forwards per word, language fidelity, FLORES+ truncation), 2026-11-21.

Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.
Spec: specs/comparison_experiment/checkpoint-4/preregistration.md (§3, §5, §6, §10).

Two stages, one script (as the checkpoint 1 to 3 renderers):
1. derive: reads the per-item rows (`results/<exp>/items.csv`, none in git) of
   cp4-dllm-{mgsm,flores,ifeval} (L2R = `ptau1.0-b16`, PARD tau 0.9 = `ptau0.9-b16`),
   cp3-dllm-{mgsm,ifeval} (PARD on MGSM and IFEval, §7 rule), cp3-ar-* (Qwen2.5-7B AR) and
   cp1-main-* (k = 1 and threshold tau 0.9), plus `results/cp4-dllm-*/summary_language_fidelity.csv`
   and checkpoint 3's `plots/data/cells.csv`. Writes plots/data/:
   - cells.csv: checkpoint 3's rows copied as they are, plus the new checkpoint 4 cells (L2R on the
     three benchmarks, PARD on FLORES+, the PARD MGSM replicate as `pard-rep`), same columns and
     same derivation as checkpoint 3 (forwards per word and per content token as ratios of sums,
     word breaks with the IFEval response-language exclusion and a bootstrap CI, scores with
     table37.quality_scores);
   - fwd_table.csv: forwards per generated / content token and per output word, content tokens per
     output word, mean generated tokens and output words, per benchmark x lang x role;
   - fidelity.csv: language fidelity (lpr, CI95, n) of the checkpoint 4 cells;
   - flores_truncation.csv: FLORES+ outputs stopped by the token cap, and what they look like;
   - checks.md: the derivation checks (expected: 0 differences).
2. plot: reads plots/data/ and analysis/tables/ (written by scripts/checkpoint4.py) and, when it
   exists, analysis/mechanism/first_divergence_types.csv; writes plots/fig*.png (labels in Spanish).
   Figure 5 is skipped with a message while the mechanism file is absent.

Reuses src/dllm_planners/analysis: items (read_items_csv), table37 (word breaks, IFEval exclusion,
scores), checkpoint4 (cell sources). Descriptive. Not reviewed by a human.

Run (from the repo root):
  uv run --with matplotlib python results/comparison-final/checkpoint-4/plots/make_plots.py [--results-dir results] [--stage derive|plot|all]
"""

from __future__ import annotations

import argparse
import csv
import sys
import textwrap
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

N_BOOT, SEED = 10_000, 0
LANGS = ("es", "en")
BENCHES = ("mgsm", "flores", "ifeval")
BN = {"mgsm": "MGSM", "ifeval": "IFEval", "flores": "FLORES+", "mgsm+ifeval": "MGSM + IFEval"}
ES, EN = "#c2410c", "#1d4ed8"
COL = {"es": ES, "en": EN}
LANG_ES = {"es": "español", "en": "inglés"}
PCT = {"mgsm": True, "ifeval": True, "flores": False}
YLAB = {
    "mgsm": "exact match (%)",
    "ifeval": "prompt-level strict (%)",
    "flores": "chrF++ de corpus (0–100)",
}
V2, QWEN = "fast-dllm-v2-7b", "qwen2.5-7b-instruct-ar"
CP3_SHA = "c1f400e"
CP4_SHA = "add67c9"

# role (checkpoint4.py) -> (cells.csv key, label)
ROLE_CELL = {"k1": "co-k1", "tau": "tau", "pard": "pard", "l2r": "l2r", "qwen": "qwen"}
ROLE_LABEL = {
    "k1": "k = 1",
    "tau": "threshold τ = 0,9",
    "pard": "PARD τ = 0,9",
    "l2r": "L2R (τ = 1,0)",
    "qwen": "Qwen2.5-7B AR",
}
FWD_ROLES = ("k1", "tau", "pard", "l2r", "qwen")

# New checkpoint 4 cells: key -> (family, label, {benchmark: experiment}, setting)
CELLS4 = {
    "l2r": (
        "L2R",
        "L2R threshold-prefix τ = 1,0",
        {b: f"cp4-dllm-{b}" for b in BENCHES},
        "ptau1.0-b16",
    ),
    "pard": ("PARD", "PARD τ = 0,9", {"flores": "cp4-dllm-flores"}, "ptau0.9-b16"),
    "pard-rep": (
        "PARD",
        "PARD τ = 0,9 (réplica cp4)",
        {"mgsm": "cp4-dllm-mgsm"},
        "ptau0.9-b16",
    ),
}
CELL_COLS = (
    "benchmark,cell,family,k,label,checkpoint,model,experiment,setting,lang,n_items,nfe_gen,"
    "out_words,fwd_per_word,n_content,fwd_per_token,words_noexcl,word_breaks_noexcl,n_items_wb,"
    "words,word_breaks,wb_per_100,wb_ci95_low,wb_ci95_high,score,score_ci95_low,score_ci95_high,"
    "score_metric,n_items_score"
).split(",")

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

BASE_FOOT = (
    "NVIDIA L4, bf16, greedy, Fast-dLLM v2 7B y Qwen2.5-7B a batch 16. L2R = threshold-prefix τ = 1,0; PARD = threshold-prefix τ = 0,9. "
    f"Checkpoint 4 (L2R, PARD en FLORES+ y la réplica de PARD en MGSM): VM de Franco ({CP4_SHA}); PARD en MGSM e IFEval: checkpoint 3, misma VM ({CP3_SHA}); "
    "k = 1 y threshold τ = 0,9: checkpoint 1, VM de Ciro (identidad de tokens entre VMs no medida). "
    "Palabras rotas = (non_word + splice) cada 100 palabras, det2, Zipf τ 1,5, exclusión de idioma de respuesta en IFEval (28 pares): métrica no validada. "
    "Descriptivo. No revisado por una persona."
)


class Paths:
    def __init__(self, results: Path):
        self.R = results
        self.CK4 = results / "comparison-final" / "checkpoint-4"
        self.CK3 = results / "comparison-final" / "checkpoint-3"
        self.TABLES = self.CK4 / "analysis" / "tables"
        self.MECH = self.CK4 / "analysis" / "mechanism" / "first_divergence_types.csv"
        self.OUT = self.CK4 / "plots"
        self.DATA = self.OUT / "data"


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


def num(v):
    return None if v in ("", None) else float(v)


def dec(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


# =============================================================================================
# Stage 1: derive
# =============================================================================================


def load_items(P):
    """{experiment: typed items rows} for every experiment this checkpoint reads."""
    from dllm_planners.analysis import items as I

    exps = [f"cp4-dllm-{b}" for b in BENCHES] + ["cp3-dllm-mgsm", "cp3-dllm-ifeval"]
    exps += [f"cp3-ar-{b}" for b in BENCHES] + [f"cp1-main-{b}" for b in BENCHES]
    out = {}
    for exp in exps:
        rs = I.read_items_csv(P.R / exp / "items.csv")
        for r in rs:
            assert (
                r["bw_scorer"] == "broken_words@2"
                and r["bw_tau"] == 1.5
                and r["split"].startswith("main")
            ), (exp, r["item_id"], r["split"])
        out[exp] = rs
    return out


def boot_ratio(num_, den):
    """Checkpoint 3's word-break CI: percentile bootstrap over the cell's items, ratio of sums."""
    rng = np.random.default_rng(SEED)
    n = len(num_)
    c = rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(np.float64)
    lo, hi = np.percentile(100 * (c @ num_) / (c @ den), [2.5, 97.5])
    return float(lo), float(hi)


def cell_row(rs, meta):
    """One checkpoint-3-style cells.csv row per language of one cell (same formulas as
    checkpoint 3's derive_cells)."""
    from dllm_planners.analysis import table37 as T37

    T37._check_stamp(rs)
    kept, _ = T37.exclude_response_language(rs)
    scores = {s["lang"]: s for s in T37.quality_scores(rs, n_resamples=N_BOOT, seed=SEED)}
    out = []
    for lang in LANGS:
        allr = [r for r in rs if r["lang"] == lang]
        assert all(r["n_content"] is not None and r["nfe_gen"] is not None for r in allr)
        wbr = [
            r
            for r in kept
            if r["lang"] == lang and r["bw_words"] and T37.word_break_count(r) is not None
        ]
        num_ = np.array([T37.word_break_count(r) for r in wbr], float)
        den = np.array([r["bw_words"] for r in wbr], float)
        lo, hi = boot_ratio(num_, den)
        sc = scores[lang]
        out.append(
            {
                **meta,
                "lang": lang,
                "n_items": len(allr),
                "nfe_gen": sum(r["nfe_gen"] for r in allr),
                "out_words": sum(r["out_words"] for r in allr),
                "fwd_per_word": sum(r["nfe_gen"] for r in allr) / sum(r["out_words"] for r in allr),
                "n_content": sum(r["n_content"] for r in allr),
                "fwd_per_token": sum(r["nfe_gen"] for r in allr)
                / sum(r["n_content"] for r in allr),
                "words_noexcl": sum(r["bw_words"] for r in allr),
                "word_breaks_noexcl": sum(T37.word_break_count(r) for r in allr),
                "n_items_wb": len(wbr),
                "words": int(den.sum()),
                "word_breaks": int(num_.sum()),
                "wb_per_100": 100 * num_.sum() / den.sum(),
                "wb_ci95_low": lo,
                "wb_ci95_high": hi,
                "score": sc["score"],
                "score_ci95_low": sc["ci95_low"],
                "score_ci95_high": sc["ci95_high"],
                "score_metric": sc["metric"],
                "n_items_score": sc["n_items"],
            }
        )
    return out


def select(data, exp, setting):
    rs = [r for r in data[exp] if r["setting"] == setting]
    assert rs, (exp, setting)
    return rs


def derive_cells(P, data, log):
    cp3 = rows(P.CK3 / "plots" / "data" / "cells.csv")
    assert list(cp3[0].keys()) == CELL_COLS, "checkpoint 3 cells.csv columns changed"
    new = []
    for key, (family, label, exps, setting) in CELLS4.items():
        for b, exp in exps.items():
            rs = select(data, exp, setting)
            assert all(r["model"] == V2 for r in rs)
            meta = {
                "benchmark": b,
                "cell": key,
                "family": family,
                "k": None,
                "label": label,
                "checkpoint": 4,
                "model": V2,
                "experiment": exp,
                "setting": setting,
            }
            new.extend(cell_row(rs, meta))
    write_csv(P.DATA / "cells.csv", cp3 + new, CELL_COLS)
    log.append(
        f"- cells.csv: {len(cp3)} rows copied unchanged from checkpoint-3/plots/data/cells.csv, plus {len(new)} checkpoint 4 rows "
        f"(L2R on MGSM, FLORES+ and IFEval; PARD on FLORES+; the PARD MGSM replicate as `pard-rep`), derived with checkpoint 3's formulas: "
        f"fwd_per_word = sum(nfe_gen) / sum(out_words), fwd_per_token = sum(nfe_gen) / sum(n_content); word breaks with the IFEval exclusion, CI95 percentile bootstrap "
        f"over the cell's items ({N_BOOT:,} resamples, seed {SEED}, ratio of sums); scores with table37.quality_scores (same bootstrap)."
    )
    return cp3, new


def compare_rows(a, b, cols, tol=0.0):
    """Number of differing values between two cells.csv-like rows (numbers within tol)."""
    diffs = []
    for c in cols:
        x, y = a.get(c), b.get(c)
        xs, ys_ = ("" if x is None else str(x)), ("" if y is None else str(y))
        try:
            fx, fy = float(xs), float(ys_)
            if abs(fx - fy) > tol:
                diffs.append((c, xs, ys_))
        except ValueError:
            if xs != ys_:
                diffs.append((c, xs, ys_))
    return diffs


def check_cells(P, data, cp3, new, log):
    from dllm_planners.analysis.checkpoint4 import cell_sources

    numeric = [
        c
        for c in CELL_COLS
        if c not in ("benchmark", "cell", "family", "k", "label", "checkpoint", "experiment")
    ]
    # 1. PARD MGSM replicate == checkpoint 3's PARD row, exactly.
    n_diff = n_val = 0
    for lang in LANGS:
        rep = next(r for r in new if r["cell"] == "pard-rep" and r["lang"] == lang)
        ref = next(
            r for r in cp3 if r["benchmark"] == "mgsm" and r["cell"] == "pard" and r["lang"] == lang
        )
        d = compare_rows(rep, ref, numeric, tol=0.0)
        n_diff += len(d)
        n_val += len(numeric)
        for c, x, y in d:
            log.append(f"  - DIFF pard-rep {lang} {c}: {x} vs {y}")
    log.append(
        f"- PARD MGSM replicate (cp4-dllm-mgsm ptau0.9-b16) vs checkpoint 3's PARD row (cp3-dllm-mgsm), {len(numeric)} columns x 2 languages, exact equality: {n_val} values, {n_diff} differ."
    )
    # 2. Checkpoint 4 scores and word breaks vs analysis/tables/square.csv.
    sq = {(r["benchmark"], r["lang"], r["role"]): r for r in rows(P.TABLES / "square.csv")}
    n_chk = n_diff = 0
    for r in new:
        role = "pard" if r["cell"] == "pard-rep" else r["cell"]
        s = sq[(r["benchmark"], r["lang"], role)]
        scale = 100.0 if PCT[r["benchmark"]] else 1.0
        pairs = [
            (scale * r["score"], float(s["score"])),
            (r["wb_per_100"], float(s["word_breaks_per_100"])),
            (r["n_items_score"], int(s["n_score"])),
            (r["n_items_wb"], int(s["n_word_breaks"])),
        ]
        for x, y in pairs:
            n_chk += 1
            if abs(x - y) > 1e-9:
                n_diff += 1
                log.append(f"  - DIFF square {r['benchmark']} {r['lang']} {r['cell']}: {x} vs {y}")
    log.append(
        f"- Checkpoint 4 rows vs analysis/tables/square.csv (score x 100 for accuracy, word breaks per 100 words, n score, n word breaks; the replicate against square's PARD row, which is cp3): {n_chk} values, {n_diff} differ (tolerance 1e-9)."
    )
    # 3. Reference rows recomputed from results/ vs checkpoint 3's cells.csv (same items?).
    src = cell_sources("cp3")
    n_val = n_diff = 0
    for b in BENCHES:
        for role in ("k1", "tau", "qwen", "pard"):
            exp, setting = src[(b, role)]
            if exp.startswith("cp4"):
                continue
            cell = ROLE_CELL[role]
            refs = [r for r in cp3 if r["benchmark"] == b and r["cell"] == cell]
            meta = {c: refs[0][c] for c in CELL_COLS[:9]}
            got = cell_row(select(data, exp, setting), meta)
            for g in got:
                ref = next(r for r in refs if r["lang"] == g["lang"])
                d = compare_rows(g, ref, numeric, tol=1e-12)
                n_val += len(numeric)
                n_diff += len(d)
                for c, x, y in d:
                    log.append(f"  - DIFF {b} {cell} {g['lang']} {c}: {x} vs {y}")
    log.append(
        f"- Reference rows (k = 1, threshold τ 0.9, Qwen, checkpoint 3 PARD) recomputed from results/<exp>/items.csv in this checkout vs checkpoint 3's cells.csv: {n_val} values, {n_diff} differ (tolerance 1e-12)."
    )
    # 4. Item ids: the same ids per language in every cell of a benchmark.
    for b in BENCHES:
        sets = {}
        for role in ("k1", "tau", "pard", "l2r", "qwen"):
            exp, setting = src[(b, role)]
            for lang in LANGS:
                sets[(role, lang)] = frozenset(
                    r["item_id"] for r in select(data, exp, setting) if r["lang"] == lang
                )
        ok = all(sets[(r, lang)] == sets[("l2r", lang)] for r, lang in sets)
        log.append(
            f"- Item ids, {BN[b]}: {'the same' if ok else 'NOT the same'} {len(sets[('l2r', 'es')])} ids per language in k = 1, threshold, PARD, L2R and Qwen."
        )


def derive_fwd(P, data, log):
    from dllm_planners.analysis.checkpoint4 import cell_sources

    src = cell_sources("cp3")
    out = []
    for b in BENCHES:
        for role in FWD_ROLES:
            exp, setting = src[(b, role)]
            rs = select(data, exp, setting)
            for lang in LANGS:
                rl = [r for r in rs if r["lang"] == lang]
                nfe = sum(r["nfe_gen"] for r in rl)
                gen = sum(r["n_generated"] for r in rl)
                cont = sum(r["n_content"] for r in rl)
                words = sum(r["out_words"] for r in rl)
                out.append(
                    {
                        "benchmark": b,
                        "lang": lang,
                        "role": role,
                        "label": ROLE_LABEL[role],
                        "experiment": exp,
                        "setting": setting,
                        "n_items": len(rl),
                        "fwd_per_gen_token": nfe / gen,
                        "fwd_per_content_token": nfe / cont,
                        "fwd_per_word": nfe / words,
                        "content_tokens_per_word": cont / words,
                        "mean_n_generated": gen / len(rl),
                        "mean_out_words": words / len(rl),
                        "nfe_gen": nfe,
                        "n_generated": gen,
                        "n_content": cont,
                        "out_words": words,
                    }
                )
    write_csv(P.DATA / "fwd_table.csv", out)
    # check against analysis/tables/lengths.csv
    ln = {(r["benchmark"], r["role"], r["lang"]): r for r in rows(P.TABLES / "lengths.csv")}
    n = d = 0
    for r in out:
        ref = ln[(r["benchmark"], r["role"], r["lang"])]
        for a, b_ in (
            ("mean_n_generated", "mean_n_generated"),
            ("mean_out_words", "mean_out_words"),
        ):
            n += 1
            if abs(r[a] - float(ref[b_])) > 1e-9:
                d += 1
                log.append(f"  - DIFF lengths {r['benchmark']} {r['role']} {r['lang']} {a}")
    log.append(
        f"- fwd_table.csv: {len(out)} rows (benchmark x lang x role: k = 1, threshold τ 0.9, PARD, L2R, Qwen; PARD on MGSM and IFEval from checkpoint 3), ratios of sums over all items: "
        f"fwd_per_gen_token = sum(nfe_gen) / sum(n_generated), fwd_per_content_token = sum(nfe_gen) / sum(n_content), fwd_per_word = sum(nfe_gen) / sum(out_words), content_tokens_per_word = sum(n_content) / sum(out_words). "
        f"Mean generated tokens and output words vs analysis/tables/lengths.csv: {n} values, {d} differ (tolerance 1e-9)."
    )
    return out


def derive_fidelity(P, log):
    out = []
    missing = []
    for b in BENCHES:
        exp = f"cp4-dllm-{b}"
        path = P.R / exp / "summary_language_fidelity.csv"
        if not path.exists():
            missing.append(str(path))
            continue
        for r in rows(path):
            keep = (r["reading"] == "strip_math" and r["subset"] == "all") or (
                b == "ifeval" and r["reading"] == "strip_math" and r["subset"] == "same_lang"
            )
            if not keep:
                continue
            cell = (
                "l2r" if r["setting"] == "ptau1.0-b16" else ("pard-rep" if b == "mgsm" else "pard")
            )
            out.append(
                {
                    "benchmark": b,
                    "cell": cell,
                    "lang": r["lang"],
                    "experiment": exp,
                    "setting": r["setting"],
                    "reading": r["reading"],
                    "subset": r["subset"],
                    "n_samples": int(r["n_samples"]),
                    "n_evaluated": int(r["n_evaluated"]),
                    "n_pass": int(r["n_pass"]),
                    "lpr": float(r["lpr"]),
                    "lpr_ci95_low": float(r["lpr_lo"]),
                    "lpr_ci95_high": float(r["lpr_hi"]),
                    "fail_labels": r["fail_labels"],
                }
            )
    out.sort(key=lambda r: (BENCHES.index(r["benchmark"]), r["cell"], r["subset"], r["lang"]))
    write_csv(P.DATA / "fidelity.csv", out)
    log.append(
        f"- fidelity.csv: {len(out)} rows from results/cp4-dllm-*/summary_language_fidelity.csv (language_fidelity@1; reading strip_math, subset all; IFEval also same_lang). "
        "lpr = responses whose every kept line passes the language check / responses evaluated; CI95 = percentile bootstrap clustered by prompt (2,000 resamples), as in the summary. "
        "PARD on IFEval (cp3-dllm-ifeval) has no language-fidelity summary, so it is absent."
        + (f" Missing files: {missing}." if missing else "")
    )


def derive_truncation(P, data, log):
    from dllm_planners.analysis.checkpoint4 import cell_sources

    src = cell_sources("cp3")
    out = []
    for role in FWD_ROLES:
        exp, setting = src[("flores", role)]
        rs = select(data, exp, setting)
        for lang in LANGS:
            rl = [r for r in rs if r["lang"] == lang]
            for r in rl:
                assert r["truncated"] == (r["stopped_by"] == "length"), r["item_id"]
            tr = [r for r in rl if r["truncated"]]
            nt = [r for r in rl if not r["truncated"]]
            mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
            out.append(
                {
                    "role": role,
                    "label": ROLE_LABEL[role],
                    "experiment": exp,
                    "setting": setting,
                    "lang": lang,
                    "n": len(rl),
                    "n_truncated": len(tr),
                    "share_truncated": len(tr) / len(rl),
                    "trunc_share_newline_cut": mean(
                        [float(bool(r["flores_newline_cut"])) for r in tr]
                    ),
                    "trunc_share_empty": mean([float(bool(r["flores_empty"])) for r in tr]),
                    "nontrunc_share_newline_cut": mean(
                        [float(bool(r["flores_newline_cut"])) for r in nt]
                    ),
                    "mean_chrf_sentence_truncated": mean([r["chrf_sentence"] for r in tr]),
                    "mean_chrf_sentence_not_truncated": mean([r["chrf_sentence"] for r in nt]),
                }
            )
    write_csv(P.DATA / "flores_truncation.csv", out)
    log.append(
        '- flores_truncation.csv: FLORES+ rows of k = 1, threshold τ 0.9, PARD, L2R and Qwen. `truncated` is `stopped_by == "length"` '
        "(analysis/items.py; checked on every row here), i.e. the 128-token cap was reached without a stop token. `flores_newline_cut` "
        "(scoring/flores.py) is true when cutting the stripped output at its first newline changed it: the model wrote a line break and kept "
        "writing, and only the text before the first newline is scored. `flores_empty`: nothing left to score. `chrf_sentence` is the per-sentence "
        "chrF++ (display only; the benchmark score is corpus chrF++), averaged here over items."
    )
    return out


def derive(P):
    P.DATA.mkdir(parents=True, exist_ok=True)
    data = load_items(P)
    log = []
    cp3, new = derive_cells(P, data, log)
    check_cells(P, data, cp3, new, log)
    derive_fwd(P, data, log)
    derive_fidelity(P, log)
    derive_truncation(P, data, log)
    with open(P.DATA / "checks.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("# Derivation checks (written by make_plots.py)\n\n")
        f.write(
            "Rows: results/<exp>/items.csv of cp4-dllm-*, cp3-dllm-{mgsm,ifeval}, cp3-ar-* and cp1-main-* in this checkout. "
            "Expected: 0 differences everywhere. Descriptive. Not reviewed by a human.\n\n"
        )
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


# =============================================================================================
# Stage 2: plot
# =============================================================================================


def footer(fig, text, width=None):
    fig.text(
        0.01,
        0.005,
        textwrap.fill(f"{text} {BASE_FOOT}", width or int(fig.get_figwidth() * 19)),
        fontsize=6.8,
        color="#555",
        ha="left",
        va="bottom",
    )


def save(P, fig, name, bottom=0.1, top=1.0):
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.savefig(P.OUT / name, dpi=170)
    plt.close(fig)
    print(f"wrote {P.OUT / name}")


def load_cells(P):
    out = []
    for r in rows(P.DATA / "cells.csv"):
        r = dict(r)
        for c in (
            "fwd_per_word",
            "fwd_per_token",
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


def score_y(c):
    sc = 100.0 if PCT[c["benchmark"]] else 1.0
    lo, hi = c["score_ci95_low"], c["score_ci95_high"]
    return (
        sc * c["score"],
        (sc * lo if lo is not None else None),
        (sc * hi if hi is not None else None),
    )


def wb_y(c):
    return c["wb_per_100"], c["wb_ci95_low"], c["wb_ci95_high"]


def symlog(ax, axis, lin=0.05, top=None):
    getattr(ax, f"set_{axis}scale")("symlog", linthresh=lin, linscale=0.4)
    ticks = [t for t in (0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if top is None or t <= top * 1.6]
    loc = getattr(ax, f"{axis}axis")
    loc.set_major_locator(FixedLocator(ticks))
    loc.set_minor_locator(NullLocator())
    loc.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


CAT_ES = {
    "relevant": "relevante",
    "present": "presente",
    "below δ": "bajo δ",
    "reverse": "inverso",
    "inconclusive": "inconcluso",
}


def reading_es(s):
    for a, b in (
        ("cannot tell 0 from", "no distingue 0 de"),
        ("above 0, size not resolved against", "sobre 0, tamaño no resuelto frente a"),
        ("above 0, below", "sobre 0, bajo"),
        (", 0 not excluded", ", sin excluir 0"),
        ("at least", "al menos"),
        ("below 0", "bajo 0"),
        ("below", "bajo"),
    ):
        s = s.replace(a, b)
    return s.replace(".0 ", " ").replace(" 1 chrF++", " 1 chrF++")


# --------------------------------------------------------------------------------- figure 1
def fig1_forest(P):
    sc = rows(P.TABLES / "scores.csv")
    wb = rows(P.TABLES / "word_breaks.csv")
    get = lambda t, s, q: next(r for r in t if r["scope"] == s and r["question"] == q)  # noqa: E731
    panels = [
        (
            "Exactitud (pp): MGSM e IFEval (no son test)",
            sc,
            ("mgsm", "ifeval", "mgsm+ifeval"),
            2.0,
            5.0,
            "pp",
        ),
        ("chrF++ de corpus: FLORES+ (benchmark testeado)", sc, ("flores",), 1.0, 1.0, "chrF++"),
        (
            "Palabras rotas cada 100 palabras (métrica no validada; FLORES+ es test secundario, MGSM e IFEval descriptivos)",
            wb,
            ("mgsm", "flores", "ifeval"),
            None,
            0.25,
            "palabras rotas / 100 palabras",
        ),
    ]
    nrows = [2 * len(p[2]) for p in panels]
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), gridspec_kw={"height_ratios": nrows})
    qname = {"Q1": "Q1, margen en español", "Q2": "Q2, interacción (es − en)"}
    for ax, (title, tab, scopes, thr, delta, unit) in zip(axs, panels, strict=True):
        ylabels, y = [], 0
        lo_all, hi_all = [0.0], [0.0]
        for s in scopes:
            for q in ("Q1", "Q2"):
                r = get(tab, s, q)
                est, l95, h95 = float(r["estimate"]), float(r["ci95_low"]), float(r["ci95_high"])
                l90, h90 = float(r["ci90_low"]), float(r["ci90_high"])
                yy = -y
                tested = s == "flores"
                if tested:
                    ax.axhspan(yy - 0.5, yy + 0.5, color="#fde68a", alpha=0.45, lw=0, zorder=0)
                ax.plot([l95, h95], [yy, yy], color="#111", lw=1.2, zorder=3)
                ax.plot([l90, h90], [yy, yy], color="#111", lw=3.6, solid_capstyle="butt", zorder=3)
                ax.plot(
                    est, yy, "o", ms=7, color=ES if q == "Q1" else "#7c3aed", mec="#111", zorder=4
                )
                if tested:
                    note = f"{CAT_ES.get(r['category'], r['category'])} ({'test secundario' if tab is wb else 'test'})"
                    if r["threshold_reading"]:
                        note += f"; {reading_es(r['threshold_reading'])}"
                elif r["threshold_reading"]:
                    note = reading_es(r["threshold_reading"]) + " (estimación)"
                else:
                    note = "descriptivo"
                ax.text(
                    1.01,
                    yy,
                    f"{dec(est)} [{dec(l95)}, {dec(h95)}]  {note}",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    fontsize=8,
                    fontweight="bold" if tested else "normal",
                )
                ylabels.append((yy, f"{BN[s]} · {qname[q]}", tested))
                lo_all.append(l95)
                hi_all.append(h95)
                y += 1
        ax.axvspan(-delta, delta, color="#9ca3af", alpha=0.22, lw=0, zorder=0)
        ax.axvline(0, color="#444", lw=0.9)
        if thr is not None:
            ax.axvline(thr, color="#b91c1c", ls="--", lw=1.2)
            ax.text(
                thr,
                0.62,
                f" umbral de relevancia {dec(thr, 0)} {unit}",
                color="#b91c1c",
                fontsize=7.5,
                va="bottom",
            )
        ax.text(
            -delta,
            0.62,
            f" banda ±δ = ±{dec(delta, 2 if delta < 1 else 0)}",
            color="#4b5563",
            fontsize=7.5,
            va="bottom",
        )
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
        )
        ax.set_yticks([t[0] for t in ylabels])
        ax.set_yticklabels([t[1] for t in ylabels], fontsize=8.5)
        for tl, t in zip(ax.get_yticklabels(), ylabels, strict=True):
            if t[2]:
                tl.set_fontweight("bold")
        ax.set_ylim(-y + 0.5, 0.9)
        lo, hi = min(lo_all + [-delta]), max(hi_all + [delta, thr or 0])
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel(f"{unit} (positivo = PARD peor que L2R)", fontsize=9)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(
        "Figura 1. Q1 y Q2 por benchmark (L2R vs PARD τ = 0,9), IC 95 % e IC 90 %",
        fontsize=12,
        y=0.995,
    )
    footer(
        fig,
        'Q1 = score_es(L2R) − score_es(PARD); Q2 = Q1 − margen en inglés; en palabras rotas, PARD − L2R. Línea fina: IC 95 %; gruesa: IC 90 % (el que usa "bajo δ"). '
        "Bootstrap pareado por ítem (es y en juntos), 10.000 remuestreos, semilla 0. Banda gris: ±δ (5 pp, 1 chrF++, 0,25). Línea roja: umbral de relevancia (2 pp, 1 chrF++; palabras rotas sin umbral). "
        "Fondo amarillo: FLORES+, el único benchmark testeado (§5); las etiquetas de exactitud son estimaciones y se leen contra el umbral, no contra δ. IFEval: PARD del checkpoint 3 (§7); palabras rotas en IFEval sin los 28 pares con instrucción de idioma. "
        "Fuente: analysis/tables/scores.csv y word_breaks.csv (scripts/checkpoint4.py).",
        width=215,
    )
    save(P, fig, "fig1-forest.png", bottom=0.11, top=0.97)


# --------------------------------------------------------------------------------- figure 2
def fig2_decomposition(P):
    dec_rows = {r["scope"]: r for r in rows(P.TABLES / "decomposition.csv")}
    groups = [(("mgsm", "ifeval", "mgsm+ifeval"), "pp"), (("flores",), "chrF++")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [3, 1.35]})
    gray, orange = "#9ca3af", "#ea580c"
    for ax, (scopes, unit) in zip(axs, groups, strict=True):
        ticks = []
        for i, s in enumerate(scopes):
            r = dec_rows[s]
            g, gl, gh = (
                float(r["g_pard"]),
                float(r["g_pard_ci95_low"]),
                float(r["g_pard_ci95_high"]),
            )
            l2, l2l, l2h = (
                float(r["g_l2r"]),
                float(r["g_l2r_ci95_low"]),
                float(r["g_l2r_ci95_high"]),
            )
            it, il, ih = (
                float(r["interaction"]),
                float(r["interaction_ci95_low"]),
                float(r["interaction_ci95_high"]),
            )
            x0 = i * 4.6
            x1, x2 = x0 + 1.2, x0 + 2.4
            # stacked G(PARD) = G(L2R) + I
            ax.bar(x0, l2, width=0.8, color=gray, edgecolor="#374151")
            ax.bar(x0, it, bottom=l2, width=0.8, color=orange, edgecolor="#374151")
            ax.errorbar(
                x0, g, yerr=[[g - gl], [gh - g]], fmt="_", ms=14, color="#111", capsize=4, lw=1.2
            )
            ax.bar(x1, l2, width=0.8, color=gray, edgecolor="#374151")
            ax.errorbar(
                x1, l2, yerr=[[l2 - l2l], [l2h - l2]], fmt="none", color="#111", capsize=4, lw=1.2
            )
            ax.bar(x2, it, width=0.8, color=orange, edgecolor="#374151")
            ax.errorbar(
                x2, it, yerr=[[it - il], [ih - it]], fmt="none", color="#111", capsize=4, lw=1.2
            )
            for xx, v in ((x0, g), (x1, l2), (x2, it)):
                ax.annotate(
                    dec(v),
                    (xx, v),
                    xytext=(9, 2),
                    textcoords="offset points",
                    fontsize=7.5,
                    color="#111",
                )
            share = float(r["share"])
            ax.text(
                x1,
                1.0,
                f"{BN[s]}\nI / G(PARD) = {dec(share)} [{dec(float(r['share_ci95_low']))}, {dec(float(r['share_ci95_high']))}]",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
            ticks += [(x0, "G(PARD)\n= G(L2R) + I"), (x1, "G(L2R)"), (x2, "I = Q2")]
        ax.axhline(0, color="#444", lw=0.9)
        ax.set_xticks([t[0] for t in ticks])
        ax.set_xticklabels([t[1] for t in ticks], fontsize=8)
        ax.set_ylabel(f"déficit extra del español\nvs Qwen ({unit})")
        ax.grid(axis="y", alpha=0.3)
    handles = [
        plt.Rectangle(
            (0, 0), 1, 1, color=gray, ec="#374151", label="G(L2R): lo que queda respecto de L2R"
        ),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            color=orange,
            ec="#374151",
            label="I = Q2: interacción (parte que se va al quitar los commits paralelos de PARD)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.95),
    )
    fig.suptitle(
        "Figura 2. Descomposición del déficit extra del español: G(PARD) = I + G(L2R)",
        fontsize=12,
        y=0.995,
    )
    footer(
        fig,
        "G(X) = (en − es)_X − (en − es)_Qwen; I = Q2. Reportado, no testeado. G(L2R) mezcla pesos, objetivo de difusión y contexto de máscara: este diseño no los separa. "
        "Barras de error: IC 95 % del bootstrap pareado por ítem (10.000 remuestreos, semilla 0, un mismo sorteo para los tres contrastes; la identidad se cumple en cada réplica). "
        "IFEval: PARD del checkpoint 3 (§7). Fuente: analysis/tables/decomposition.csv.",
        width=210,
    )
    save(P, fig, "fig2-decomposition.png", bottom=0.11, top=0.89)


# --------------------------------------------------------------------------------- figure 3
def fig3_square(P, cells):
    sq = {(r["benchmark"], r["lang"], r["role"]): r for r in rows(P.TABLES / "square.csv")}
    cmap = {(c["benchmark"], c["cell"], c["lang"]): c for c in cells if c["cell"] != "pard-rep"}
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.4))
    orders = [
        ("k1", "tau", "orden por confianza (k = 1 → threshold τ = 0,9)", "-", "o"),
        ("l2r", "pard", "izquierda a derecha (L2R → PARD)", "--", "s"),
    ]
    for j, b in enumerate(BENCHES):
        for i, what in enumerate(("score", "wb")):
            ax = axs[i][j]
            tops = []
            for lang in LANGS:
                for a, b_, _, ls, mk in orders:
                    xs, yv, lo, hi = [], [], [], []
                    for x, role in ((0, a), (1, b_)):
                        s = sq[(b, lang, role)]
                        c = cmap[(b, ROLE_CELL[role], lang)]
                        if what == "score":
                            y = float(s["score"])
                            cy, cl, ch = score_y(c)
                            assert abs(cy - y) < 1e-9, (b, lang, role)
                        else:
                            y = float(s["word_breaks_per_100"])
                            cy, cl, ch = wb_y(c)
                            assert abs(cy - y) < 1e-9, (b, lang, role)
                        xs.append(x + (-0.03 if a == "k1" else 0.03))
                        yv.append(y)
                        lo.append(y - cl)
                        hi.append(ch - y)
                        tops.append(ch)
                    ax.errorbar(
                        xs,
                        yv,
                        yerr=[lo, hi],
                        color=COL[lang],
                        ls=ls,
                        marker=mk,
                        ms=7,
                        lw=1.6,
                        capsize=3,
                        elinewidth=0.8,
                        mfc="white" if a == "l2r" else COL[lang],
                    )
                    for xx, yy in zip(xs, yv, strict=True):
                        ax.annotate(
                            dec(yy, 1 if what == "score" else 2),
                            (xx, yy),
                            xytext=(6 if xx > 0.5 else -6, 0),
                            textcoords="offset points",
                            ha="left" if xx > 0.5 else "right",
                            va="center",
                            fontsize=7,
                            color=COL[lang],
                        )
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["un token por paso", "adaptativo"])
            ax.set_xlim(-0.45, 1.45)
            if what == "score":
                ax.set_ylabel(YLAB[b])
                ax.set_title(BN[b], fontsize=12)
            else:
                symlog(ax, "y", top=max(tops))
                ax.set_ylim(-0.004, max(tops) * 1.5)
                ax.set_ylabel("palabras rotas / 100 palabras\n(no validada)")
            ax.grid(alpha=0.3)
    handles = [
        plt.Line2D([], [], color="gray", ls="-", marker="o", label=orders[0][2]),
        plt.Line2D([], [], color="gray", ls="--", marker="s", mfc="white", label=orders[1][2]),
        plt.Line2D([], [], color=ES, lw=5, label="español"),
        plt.Line2D([], [], color=EN, lw=5, label="inglés"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
    )
    fig.suptitle(
        "Figura 3. Cuadrado orden × paralelismo, por benchmark e idioma", fontsize=12, y=0.995
    )
    footer(
        fig,
        "Atención: k = 1 y threshold τ = 0,9 vienen del checkpoint 1 (otra VM, la de Ciro); L2R y PARD de la VM de Franco. La identidad de tokens entre VMs no está medida, así que la diferencia entre las dos líneas puede incluir la máquina [hipótesis]. "
        "Arriba: score en todos los ítems (MGSM e IFEval en %, FLORES+ chrF++ de corpus); abajo: palabras rotas (y simétrica-log, lineal en [0; 0,05]). Barras: IC 95 % por celda (bootstrap sobre los ítems, 10.000, semilla 0; de plots/data/cells.csv). "
        "Puntos levemente corridos en x para que no se tapen. Valores: analysis/tables/square.csv.",
        width=225,
    )
    save(P, fig, "fig3-square.png", bottom=0.1, top=0.94)


# --------------------------------------------------------------------------------- figure 4
FAM_STYLE = {
    "co-reveal": dict(marker="o", ls="-"),
    "one-per-word": dict(marker="s", ls="--"),
    "random-paced": dict(marker="^", ls=":"),
    "no-adjacent-pair": dict(marker="D", ls=""),
    "shifted-boundary": dict(marker="v", ls=""),
    "threshold": dict(marker="*", ls=""),
    "PARD": dict(marker="p", ls=""),
    "L2R": dict(marker="P", ls=""),
    "LLaDA": dict(marker="h", ls=""),
    "Qwen2.5-7B (AR)": dict(marker="X", ls=""),
}
FAM_LABEL = {
    "co-reveal": "co-reveal k = 1, 2, 4, 8",
    "one-per-word": "one-per-word k = 2, 4, 8",
    "random-paced": "random-paced k = 2, 4, 8",
    "no-adjacent-pair": "no-adjacent-pair k = 2",
    "shifted-boundary": "shifted-boundary k = 2",
    "threshold": "threshold τ = 0,9",
    "PARD": "PARD τ = 0,9",
    "L2R": "L2R τ = 1,0 (nuevo, cp4)",
    "LLaDA": "LLaDA-8B k = 1, 4 (sin IC)",
    "Qwen2.5-7B (AR)": "Qwen2.5-7B AR",
}


def fig4_frontier(P, cells):
    fig, axs = plt.subplots(2, 3, figsize=(16, 10.5))
    cells = [c for c in cells if c["cell"] != "pard-rep"]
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
                            [c["fwd_per_token"] for c in fc],
                            [(wb_y if what == "wb" else score_y)(c)[0] for c in fc],
                            ls=st["ls"],
                            color=COL[lang],
                            lw=1.2,
                            alpha=0.7,
                        )
                    for c in fc:
                        y, lo, hi = (wb_y if what == "wb" else score_y)(c)
                        new = c["checkpoint"] == "4"
                        hollow = fam == "LLaDA"
                        ms = (
                            15
                            if new
                            else 13
                            if fam == "threshold"
                            else 9
                            if fam in ("PARD", "Qwen2.5-7B (AR)", "LLaDA")
                            else 6.5
                        )
                        if lo is not None:
                            ax.errorbar(
                                c["fwd_per_token"],
                                y,
                                yerr=[[y - lo], [hi - y]],
                                fmt="none",
                                ecolor=COL[lang],
                                elinewidth=0.8,
                                capsize=2,
                                alpha=0.8,
                            )
                        ax.plot(
                            c["fwd_per_token"],
                            y,
                            marker=st["marker"],
                            ms=ms,
                            ls="",
                            color=COL[lang],
                            mfc="white" if hollow else COL[lang],
                            mec="#facc15"
                            if new
                            else (
                                "black"
                                if fam in ("threshold", "PARD", "Qwen2.5-7B (AR)")
                                else COL[lang]
                            ),
                            mew=2.0 if new else (0.7 if not hollow else 1.4),
                            zorder=5 if new else 3,
                        )
                        if new:
                            ax.annotate(
                                "L2R" if fam == "L2R" else "PARD",
                                (c["fwd_per_token"], y),
                                xytext=(-8, 6),
                                textcoords="offset points",
                                ha="right",
                                fontsize=8,
                                fontweight="bold",
                                color=COL[lang],
                            )
                        if c["k"] and fam in ("co-reveal", "one-per-word", "random-paced", "LLaDA"):
                            ax.annotate(
                                str(c["k"]),
                                (c["fwd_per_token"], y),
                                xytext=(4, 3),
                                textcoords="offset points",
                                fontsize=7.5,
                                color=COL[lang],
                            )
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([0.125, 0.25, 0.5, 1, 2]))
            ax.set_xlim(left=0.11)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
            if what == "wb":
                top = max(c["wb_ci95_high"] or c["wb_per_100"] for c in sub)
                symlog(ax, "y", top=top)
                ax.set_ylim(-0.004, top * 1.5)
                ax.set_ylabel("palabras rotas / 100 palabras (no validada)")
                ax.set_title(
                    BN[b] + (" (sin one-per-word ni random-paced)" if b == "flores" else ""),
                    fontsize=12,
                )
            else:
                ax.set_ylabel(YLAB[b])
            ax.set_xlabel("forwards (decode + commit) por token generado (log)")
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
            mec="#facc15" if f == "L2R" else "gray",
            mew=2 if f == "L2R" else 1,
            label=FAM_LABEL[f],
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
        "Actualización del gráfico 33 del checkpoint 3. Nuevos del checkpoint 4, con borde amarillo y nombre: L2R en los tres benchmarks y PARD en FLORES+ (PARD en MGSM e IFEval es el del checkpoint 3; la réplica de MGSM del cp4 es idéntica y no se dibuja). "
        "x: forwards (decode + commit) / tokens de contenido (generados antes del primer stop) sobre todos los ítems, sin prefill; Qwen: un forward por token. "
        "Arriba: palabras rotas (y simétrica-log, lineal en [0; 0,05]); abajo: score en todos los ítems. Barras: IC 95 %, bootstrap sobre los ítems de la celda (10.000, semilla 0). Números chicos: k. "
        "Checkpoint 2 (k = 2) en la VM de Franco (bebc986); LLaDA a batch 1 en el 25 % de los ítems. Fuente: plots/data/cells.csv.",
        width=300,
    )
    save(P, fig, "fig4-frontier.png", bottom=0.085, top=0.93)


# --------------------------------------------------------------------------------- figure 5
MECH_CATS = (
    ("length", "diferencia de largo", "#d1d5db"),
    ("not_co_revealed", "no co-revelado", "#6b7280"),
    ("co_word_internal", "co-rev.: pieza interna de palabra", "#c2410c"),
    ("co_word_start", "co-rev.: inicio de palabra", "#f59e0b"),
    ("co_digit", "co-rev.: dígito", "#0d9488"),
    ("co_punct_space", "co-rev.: puntuación / espacio", "#2563eb"),
    ("co_other", "co-rev.: otro", "#a855f7"),
)


def fig5_mechanism(P):
    if not P.MECH.exists():
        print(
            f"fig5-mechanism.png skipped: {P.MECH} does not exist yet (run analysis/mechanism.py, then rerun --stage plot)."
        )
        return False
    rs = rows(P.MECH)
    benches = [b for b in BENCHES if any(r["benchmark"] == b for r in rs)]
    fig, axs = plt.subplots(1, len(benches), figsize=(4.3 * len(benches) + 0.5, 4.2), squeeze=False)
    for ax, b in zip(axs[0], benches, strict=True):
        for yi, lang in enumerate(LANGS):
            sub = {r["category"]: r for r in rs if r["benchmark"] == b and r["lang"] == lang}
            n_tot = sum(int(float(r["n"])) for r in sub.values())
            left = 0.0
            for cat, _, color in MECH_CATS:
                share = float(sub[cat]["share"]) if cat in sub else 0.0
                ax.barh(yi, share, left=left, color=color, edgecolor="white", height=0.62)
                if share >= 0.06:
                    ax.text(
                        left + share / 2,
                        yi,
                        dec(100 * share, 0),
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if color not in ("#d1d5db", "#f59e0b") else "#111",
                    )
                left += share
            ax.text(
                1.01,
                yi,
                f"n = {n_tot}",
                va="center",
                fontsize=8,
                transform=ax.get_yaxis_transform(),
            )
        ax.set_yticks([0, 1])
        ax.set_yticklabels([LANG_ES[lang] for lang in LANGS])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f} %"))
        ax.set_title(BN[b], fontsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for _, lab, c in MECH_CATS]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.93),
    )
    fig.suptitle(
        "Figura 5 (exploratoria). Tipo del token de PARD en la primera divergencia con L2R",
        fontsize=12,
        y=0.995,
    )
    footer(
        fig,
        "Pares L2R vs PARD con salidas distintas; categoría del token de PARD en el primer índice que difiere (co-revelado = mismo reveal_fwd que el token a su izquierda). "
        '"diferencia de largo": una salida es prefijo de la otra. Números: % del total del idioma; n = pares con divergencia. Sin piso de ruido (no hay corrida con batches mezclados, §11). '
        "Una categoría en 0 en todas las celdas no se dibuja (p. ej. no co-revelado). Exploratorio (§8), escrito después de la corrida. Fuente: analysis/mechanism/first_divergence_types.csv.",
        width=int(fig.get_figwidth() * 19),
    )
    save(P, fig, "fig5-mechanism.png", bottom=0.17, top=0.8)
    return True


# --------------------------------------------------------------------------------- figure 6
def fig6_fwd_per_word(P, cells):
    fwd = rows(P.DATA / "fwd_table.csv")
    cmap = {(c["benchmark"], c["cell"], c["lang"]): c for c in cells if c["cell"] != "pard-rep"}
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.8))
    w = 0.38
    for j, b in enumerate(BENCHES):
        for i, what in enumerate(("fwd", "wb")):
            ax = axs[i][j]
            tops = []
            for k, role in enumerate(FWD_ROLES):
                for li, lang in enumerate(LANGS):
                    x = k + (li - 0.5) * w
                    if what == "fwd":
                        r = next(
                            r
                            for r in fwd
                            if r["benchmark"] == b and r["role"] == role and r["lang"] == lang
                        )
                        v = float(r["fwd_per_word"])
                        ax.bar(x, v, width=w, color=COL[lang], alpha=0.85)
                        ax.text(x, v, dec(v), ha="center", va="bottom", fontsize=6.8)
                        tops.append(v)
                    else:
                        c = cmap[(b, ROLE_CELL[role], lang)]
                        v, lo, hi = wb_y(c)
                        ax.bar(x, v, width=w, color=COL[lang], alpha=0.85)
                        ax.errorbar(
                            x,
                            v,
                            yerr=[[v - lo], [hi - v]],
                            fmt="none",
                            ecolor="#111",
                            elinewidth=0.8,
                            capsize=2,
                        )
                        ax.text(x, hi, dec(v), ha="center", va="bottom", fontsize=6.5)
                        tops.append(hi)
            ax.set_xticks(range(len(FWD_ROLES)))
            ax.set_xticklabels(
                ["k = 1", "threshold\nτ = 0,9", "PARD\nτ = 0,9", "L2R\nτ = 1,0", "Qwen2.5-7B\nAR"],
                fontsize=8,
            )
            ax.set_ylim(0, max(tops) * 1.15)
            if what == "fwd":
                ax.set_title(BN[b], fontsize=12)
                ax.set_ylabel("forwards por palabra de salida")
            else:
                ax.set_ylabel("palabras rotas / 100 palabras\n(no validada)")
            ax.grid(axis="y", alpha=0.3)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=ES, label="español"),
        plt.Rectangle((0, 0), 1, 1, color=EN, label="inglés"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
    )
    fig.suptitle(
        "Figura 6 (descriptiva, no preregistrada). Forwards por palabra y palabras rotas por celda",
        fontsize=12,
        y=0.995,
    )
    footer(
        fig,
        "Arriba: forwards (decode + commit) / palabras de salida, cociente de sumas sobre todos los ítems (plots/data/fwd_table.csv); Qwen: un forward por token generado. "
        "Abajo: palabras rotas con IC 95 % (bootstrap sobre los ítems, 10.000, semilla 0; plots/data/cells.csv). PARD en MGSM e IFEval: checkpoint 3; en FLORES+: checkpoint 4.",
        width=225,
    )
    save(P, fig, "fig6-forwards-per-word.png", bottom=0.1, top=0.94)


def plot(P):
    cells = load_cells(P)
    fig1_forest(P)
    fig2_decomposition(P)
    fig3_square(P, cells)
    fig4_frontier(P, cells)
    fig5_mechanism(P)
    fig6_fwd_per_word(P, cells)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default="results", type=Path)
    ap.add_argument("--stage", choices=("derive", "plot", "all"), default="all")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    P = Paths(a.results_dir)
    if a.stage in ("derive", "all"):
        derive(P)
    if a.stage in ("plot", "all"):
        plot(P)


if __name__ == "__main__":
    main()
