# ruff: noqa: E501
"""Checkpoint 4 mechanism analysis (preregistration §8): token identity of L2R vs PARD, the first
divergence and its type, the co-reveal baseline, over-representation, confidence bins and the
item-level regression, 2026-11-21.

Exploratory (preregistration §8). Not reviewed by a human.

Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.

Reads (none of it in git):
- <runs-dir>/<run>/manifest.json (model.stop_ids, model.mask_id) and
  <runs-dir>/<run>/samples/<sample_id>/result.json for the three pairs of cells:
  - MGSM: L2R cp4-dllm-mgsm-…-ptau1.0 vs PARD cp4-dllm-mgsm-…-ptau0.9 (the checkpoint 4 replicate);
  - FLORES+: L2R cp4-dllm-flores-…-ptau1.0 vs PARD cp4-dllm-flores-…-ptau0.9;
  - IFEval: L2R cp4-dllm-ifeval-…-ptau1.0 vs PARD cp3-dllm-ifeval-…-ptau0.9 (the §7 rule);
- <results-dir>/{cp4-dllm-mgsm,cp4-dllm-flores,cp4-dllm-ifeval,cp3-dllm-ifeval}/items.csv
  (quality_primary; FLORES+ chrf_sentence), rows selected by run_id.

Writes <out-dir>/{items,identity,first_divergence_types,coreveal_baseline,overrep,conf_bins,
regression}.csv, one .md per table and README.md. Definitions: analysis/divergence.py and the
README. Everything is descriptive: no label, no test.

Run (from the repo root; no GPU, no model):
  uv run python results/comparison-final/checkpoint-4/analysis/mechanism.py [--runs-dir runs] [--results-dir results] [--out-dir results/comparison-final/checkpoint-4/analysis/mechanism]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dllm_planners.analysis.divergence import (
    CATEGORIES,
    CONF_LABELS,
    TYPES,
    bootstrap_ols,
    bootstrap_overrep,
    classify,
    conf_bin,
    in_scored_text,
    prepare,
    scored_token_count,
)

N_RESAMPLES = 2000
SEED = 0
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Pairing:
    benchmark: str
    l2r_run: str
    pard_run: str
    l2r_items: str
    pard_items: str
    score_column: str


PAIRINGS = (
    Pairing(
        "mgsm",
        "cp4-dllm-mgsm-fast-dllm-v2-7b-ptau1.0-b16-s0",
        "cp4-dllm-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0",
        "cp4-dllm-mgsm",
        "cp4-dllm-mgsm",
        "quality_primary",
    ),
    Pairing(
        "flores",
        "cp4-dllm-flores-fast-dllm-v2-7b-ptau1.0-b16-s0",
        "cp4-dllm-flores-fast-dllm-v2-7b-ptau0.9-b16-s0",
        "cp4-dllm-flores",
        "cp4-dllm-flores",
        "chrf_sentence",
    ),
    Pairing(
        "ifeval",
        "cp4-dllm-ifeval-fast-dllm-v2-7b-ptau1.0-b16-s0",
        "cp3-dllm-ifeval-fast-dllm-v2-7b-ptau0.9-b16-s0",
        "cp4-dllm-ifeval",
        "cp3-dllm-ifeval",
        "quality_primary",
    ),
)

COREVEAL_CATS = tuple(f"co_{t}" for t in TYPES)


@dataclass
class Group:
    """Accumulators for one benchmark x language."""

    items: list[dict] = field(default_factory=list)
    div_onehot: list[list[int]] = field(default_factory=list)  # co-revealed first div, by type
    base_counts: list[list[int]] = field(default_factory=list)  # co-revealed PARD tokens, by type
    all_types: Counter = field(default_factory=Counter)  # all PARD tokens, by type
    conf_div: Counter = field(default_factory=Counter)  # (conf_bin, category)
    conf_base: Counter = field(default_factory=Counter)  # (conf_bin, co_<type>)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_scores(path: Path, run_id: str, column: str) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["run_id"] != run_id:
                continue
            value = row[column]
            score = float(value) if row["quality_status"] == "scored" and value != "" else None
            out[row["item_id"]] = {"score": score, "pair": row["pair"], "lang": row["lang"]}
    if not out:
        raise SystemExit(f"{path}: no rows with run_id {run_id}")
    return out


def stop_and_special(manifest: dict) -> tuple[set[int], set[int]]:
    stops = set(manifest["model"]["stop_ids"])
    return stops, stops | {manifest["model"]["mask_id"]}


def fmt(x, digits: int = 4) -> str:
    if x is None:
        return ""
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, float):
        return "" if math.isnan(x) else f"{x:.{digits}f}"
    return str(x)


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([[fmt(v) for v in row] for row in rows])


def write_md(path: Path, title: str, intro: str, header: list[str], rows: list[list]) -> None:
    lines = [f"# {title}", "", intro, ""]
    if rows:
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
        lines.append("")
    lines.append("Exploratory (preregistration §8). Not reviewed by a human.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect(runs_dir: Path, results_dir: Path, notes: list[str]) -> dict[tuple[str, str], Group]:
    groups: dict[tuple[str, str], Group] = defaultdict(Group)
    for p in PAIRINGS:
        l2r_dir, pard_dir = runs_dir / p.l2r_run, runs_dir / p.pard_run
        l2r_stop, l2r_special = stop_and_special(read_json(l2r_dir / "manifest.json"))
        pard_stop, pard_special = stop_and_special(read_json(pard_dir / "manifest.json"))
        if l2r_stop != pard_stop:
            notes.append(f"{p.benchmark}: stop ids differ (L2R {l2r_stop}, PARD {pard_stop})")
        l2r_ids = {d.name for d in (l2r_dir / "samples").iterdir() if d.is_dir()}
        pard_ids = {d.name for d in (pard_dir / "samples").iterdir() if d.is_dir()}
        if l2r_ids != pard_ids:
            notes.append(
                f"{p.benchmark}: {len(l2r_ids - pard_ids)} samples only in L2R, "
                f"{len(pard_ids - l2r_ids)} only in PARD (unpaired, dropped)"
            )
        l2r_scores = read_scores(results_dir / p.l2r_items / "items.csv", p.l2r_run, p.score_column)
        pard_scores = read_scores(
            results_dir / p.pard_items / "items.csv", p.pard_run, p.score_column
        )
        flores = p.benchmark == "flores"
        l2r_coreveal_total = 0
        for sid in sorted(l2r_ids & pard_ids):
            l2r_res = read_json(l2r_dir / "samples" / sid / "result.json")
            pard_res = read_json(pard_dir / "samples" / sid / "result.json")
            l2r = prepare(l2r_res, l2r_stop, l2r_special)
            pard = prepare(pard_res, pard_stop, pard_special)
            l2r_coreveal_total += l2r.n_coreveal
            div = classify(l2r, pard)
            lang = sid.split("-")[1]
            g = groups[(p.benchmark, lang)]
            scored = None
            if flores and not div.identical:
                scored = in_scored_text(
                    div.d,
                    scored_token_count(l2r_res, l2r_stop),
                    scored_token_count(pard_res, pard_stop),
                )
            ls, ps = l2r_scores.get(sid), pard_scores.get(sid)
            if ls is None or ps is None:
                notes.append(f"{p.benchmark}: {sid} has no items.csv row in one of the cells")
            g.items.append(
                {
                    "benchmark": p.benchmark,
                    "lang": lang,
                    "sample_id": sid,
                    "pair": (ls or ps or {}).get("pair"),
                    "identical": div.identical,
                    "d": div.d,
                    "n_l2r": len(l2r.ids),
                    "n_pard": len(pard.ids),
                    "category": div.category,
                    "pard_conf": div.pard_conf,
                    "l2r_type": div.l2r_type,
                    "in_scored_text": scored,
                    "n_coreveal": pard.n_coreveal,
                    "n_sameword": pard.n_sameword,
                    "n_tokens": len(pard.ids),
                    "score_l2r": ls["score"] if ls else None,
                    "score_pard": ps["score"] if ps else None,
                }
            )
            onehot = [0] * len(TYPES)
            if div.category in COREVEAL_CATS:
                onehot[COREVEAL_CATS.index(div.category)] = 1
            g.div_onehot.append(onehot)
            base = Counter(t for t, co in zip(pard.types, pard.coreveal, strict=True) if co)
            g.base_counts.append([base[t] for t in TYPES])
            g.all_types.update(pard.types)
            if div.category not in (None, "length"):
                g.conf_div[(conf_bin(div.pard_conf), div.category)] += 1
            for tok, t, co in zip(pard.tokens, pard.types, pard.coreveal, strict=True):
                if co:
                    g.conf_base[(conf_bin(float(tok["conf"])), f"co_{t}")] += 1
        notes.append(
            f"{p.benchmark}: {len(l2r_ids & pard_ids)} paired samples; co-revealed tokens in the "
            f"L2R outputs (before the stop token): {l2r_coreveal_total}"
        )
    return groups


ITEM_COLUMNS = [
    "benchmark",
    "lang",
    "sample_id",
    "pair",
    "identical",
    "d",
    "n_l2r",
    "n_pard",
    "category",
    "pard_conf",
    "l2r_type",
    "in_scored_text",
    "n_coreveal",
    "n_sameword",
    "n_tokens",
    "score_l2r",
    "score_pard",
]


def tables(groups: dict[tuple[str, str], Group]) -> dict[str, tuple[list[str], list[list]]]:
    keys = sorted(groups, key=lambda k: ([p.benchmark for p in PAIRINGS].index(k[0]), k[1]))
    out: dict[str, tuple[list[str], list[list]]] = {}

    items = [[it[c] for c in ITEM_COLUMNS] for k in keys for it in groups[k].items]
    out["items"] = (ITEM_COLUMNS, items)

    ident = []
    for b, lang in keys:
        its = groups[(b, lang)].items
        n_id = sum(it["identical"] for it in its)
        after = sum(it["in_scored_text"] is False for it in its) if b == "flores" else None
        ident.append(
            [
                b,
                lang,
                len(its),
                n_id,
                n_id / len(its),
                sum(it["category"] == "length" for it in its),
                after,
            ]
        )
    out["identity"] = (
        [
            "benchmark",
            "lang",
            "n_items",
            "n_identical",
            "share_identical",
            "n_length",
            "n_diverge_after_cut",
        ],
        ident,
    )

    fdt = []
    for b, lang in keys:
        cats = Counter(it["category"] for it in groups[(b, lang)].items if not it["identical"])
        n_div = sum(cats.values())
        for c in CATEGORIES:
            fdt.append([b, lang, c, cats[c], cats[c] / n_div if n_div else float("nan")])
    out["first_divergence_types"] = (["benchmark", "lang", "category", "n", "share"], fdt)

    base_rows = []
    for b, lang in keys:
        g = groups[(b, lang)]
        co = np.array(g.base_counts).sum(axis=0)
        n_all = sum(g.all_types.values())
        for j, t in enumerate(TYPES):
            base_rows.append(
                [
                    b,
                    lang,
                    t,
                    int(co[j]),
                    co[j] / co.sum() if co.sum() else float("nan"),
                    g.all_types[t],
                    g.all_types[t] / n_all if n_all else float("nan"),
                ]
            )
    out["coreveal_baseline"] = (
        [
            "benchmark",
            "lang",
            "type",
            "n_coreveal_tokens",
            "share_of_coreveal",
            "n_tokens",
            "share_of_tokens",
        ],
        base_rows,
    )

    over = []
    for b, lang in keys:
        g = groups[(b, lang)]
        div, base = np.array(g.div_onehot), np.array(g.base_counts)
        est, lo, hi = bootstrap_overrep(div, base, n_resamples=N_RESAMPLES, seed=SEED)
        dsum, bsum = div.sum(axis=0), base.sum(axis=0)
        for j, t in enumerate(TYPES):
            over.append(
                [
                    b,
                    lang,
                    t,
                    int(dsum[j]),
                    int(dsum.sum()),
                    dsum[j] / dsum.sum() if dsum.sum() else float("nan"),
                    bsum[j] / bsum.sum() if bsum.sum() else float("nan"),
                    float(est[j]),
                    float(lo[j]),
                    float(hi[j]),
                ]
            )
    out["overrep"] = (
        [
            "benchmark",
            "lang",
            "type",
            "n_first_div",
            "n_first_div_coreveal",
            "share_first_div",
            "share_coreveal_baseline",
            "ratio",
            "ci_low",
            "ci_high",
        ],
        over,
    )

    conf = []
    for b, lang in keys:
        g = groups[(b, lang)]
        for scope, counter, cats in (
            ("first_divergence", g.conf_div, ("not_co_revealed", *COREVEAL_CATS)),
            ("coreveal_baseline", g.conf_base, COREVEAL_CATS),
        ):
            for label in CONF_LABELS:
                n_bin = sum(counter[(label, c)] for c in cats)
                for c in cats:
                    n = counter[(label, c)]
                    conf.append([b, lang, scope, label, c, n, n / n_bin if n_bin else float("nan")])
    out["conf_bins"] = (["benchmark", "lang", "scope", "conf_bin", "category", "n", "share"], conf)

    reg = []
    for b, lang in keys:
        its = [
            it
            for it in groups[(b, lang)].items
            if it["score_l2r"] is not None and it["score_pard"] is not None
        ]
        y = np.array([it["score_l2r"] - it["score_pard"] for it in its])
        for x in ("n_sameword", "n_coreveal"):
            X = np.array([[it[x], it["n_tokens"]] for it in its], dtype=float)
            est, lo, hi = bootstrap_ols(y, X, n_resamples=N_RESAMPLES, seed=SEED)
            for j, term in enumerate(("intercept", x, "n_tokens")):
                reg.append(
                    [
                        b,
                        lang,
                        f"delta ~ {x} + n_tokens",
                        term,
                        float(est[j]),
                        float(lo[j]),
                        float(hi[j]),
                        len(its),
                    ]
                )
    out["regression"] = (
        ["benchmark", "lang", "model", "term", "coef", "ci_low", "ci_high", "n_items"],
        reg,
    )
    return out


INTROS = {
    "items": (
        "Items",
        "One row per paired item (`items.csv`, not rendered here). Columns: identity, first "
        "divergence index `d`, lengths before the stop token, category, PARD's conf at d, L2R's "
        "token type at d, `in_scored_text` (FLORES+ only), PARD's co-reveal counts and length, "
        "and both scores (MGSM exact match, IFEval prompt-level strict, FLORES+ sentence chrF++).",
    ),
    "identity": (
        "Token identity, L2R vs PARD",
        "Items whose outputs before the first stop token are the same id sequence. `n_length`: "
        "one output is a strict prefix of the other. `n_diverge_after_cut` (FLORES+): the first "
        "divergence falls after the FLORES newline cut of both outputs, so chrF++ cannot differ.",
    ),
    "first_divergence_types": (
        "First divergence by category",
        "Share over the diverging items of each benchmark x language. Categories: `length`, "
        "`not_co_revealed` (PARD's token at d was the leftmost of its step), `co_<type>` "
        "(co-revealed with its left neighbour).",
    ),
    "coreveal_baseline": (
        "Co-reveal baseline",
        "Token types over all PARD tokens before the stop token: among co-revealed tokens and "
        "among all tokens.",
    ),
    "overrep": (
        "Over-representation at the first divergence",
        f"`ratio` = share of the type among co-revealed first divergences / its share among all "
        f"co-revealed PARD tokens. 95% percentile bootstrap over items ({N_RESAMPLES} resamples, "
        f"seed {SEED}). Empty = undefined.",
    ),
    "conf_bins": (
        "Shares by PARD confidence",
        "`first_divergence`: categories at the first divergence (length excluded) by PARD's conf "
        "of the token at d. `coreveal_baseline`: types of all co-revealed PARD tokens by their "
        "conf. Shares within each bin.",
    ),
    "regression": (
        "Item-level regression",
        f"OLS of delta = score(L2R) - score(PARD) (FLORES+: sentence chrF++) on a PARD co-reveal "
        f"count and PARD's length, with an intercept. 95% percentile bootstrap over items "
        f"({N_RESAMPLES} resamples, seed {SEED}).",
    ),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out-dir", type=Path, default=HERE / "mechanism")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    notes: list[str] = []
    groups = collect(args.runs_dir, args.results_dir, notes)
    out = tables(groups)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, (header, rows) in out.items():
        write_csv(args.out_dir / f"{name}.csv", header, rows)
        title, intro = INTROS[name]
        write_md(args.out_dir / f"{name}.md", title, intro, header, [] if name == "items" else rows)
    (args.out_dir / "checks.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    for line in notes:
        print(line)
    print(f"wrote {len(out)} tables to {args.out_dir} in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
