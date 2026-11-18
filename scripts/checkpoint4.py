"""Checkpoint 4 analysis tables (issue #27, planner vs model) from items.csv files. CPU only; no
model, no GPU. Human-run after the checkpoint 4 GPU run.

Usage:
    uv run python scripts/checkpoint4.py --pard-ifeval cp3|cp4 [--results-dir results] \
        [--out-dir results/comparison-final/checkpoint-4/tables] [--allow-missing] \
        [--n-resamples 10000] [--seed 0]

`--pard-ifeval`: which PARD IFEval cell to use, per the conditional rule of the preregistration
§7 (cp3 when the MGSM replicate matched checkpoint 3 on all 400 items, else cp4). Reads
`<results-dir>/<experiment>/items.csv` of cp1-main-*, cp3-dllm-{mgsm,ifeval}, cp3-ar-* and
cp4-dllm-*. A missing file, setting or language fails, naming it; `--allow-missing` skips it and
lists it as absent in every table. Writes CSV and Markdown tables to `--out-dir`.
Definitions: `dllm_planners.analysis.checkpoint4` and
`specs/comparison_experiment/checkpoint-4/preregistration.md` §3-§7.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dllm_planners.analysis import checkpoint4 as K
from dllm_planners.analysis.items import read_items_csv
from dllm_planners.analysis.table37 import write_csv

SPEC = "specs/comparison_experiment/checkpoint-4/preregistration.md"
NOT_REVIEWED = "Not reviewed by a human."
UNVALIDATED = "Word-break metric unvalidated (table 36 pending): it decides nothing on its own."


def load_experiments(results_dir: Path, experiments: set[str]) -> tuple[dict, dict]:
    rows: dict[str, list | None] = {}
    paths: dict[str, Path] = {}
    for exp in sorted(experiments):
        path = results_dir / exp / "items.csv"
        paths[exp] = path
        rows[exp] = read_items_csv(path) if path.is_file() else None
    return rows, paths


def _fmt(value: Any, digits: int = 2, signed: bool = True) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "NaN" if math.isnan(value) else f"{value:{'+' if signed else ''}.{digits}f}"
    return str(value)


def _ci(lo: Any, hi: Any, digits: int = 2) -> str:
    if lo is None or hi is None:
        return "n/a"
    return f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"


def _digits(metric: str) -> int:
    return 3 if metric == K.WORD_BREAKS else 2


def footer(
    sources: Sequence[str],
    rule: str,
    absent: Sequence[Mapping[str, str]],
    *,
    word_breaks: bool,
    cfg: K.Config,
) -> list[str]:
    lines = [
        "",
        f"Sources: {', '.join(sources) if sources else 'none'}.",
        f"Rule: {rule} Paired percentile bootstrap over `pair` (es and en drawn together), "
        f"{cfg.n_resamples} resamples, seed {cfg.seed}. Spec: `{SPEC}`.",
    ]
    if absent:
        lines.append(
            "Absent cells (skipped, --allow-missing): "
            + "; ".join(f"{a['benchmark']}/{a['role']} ({a['reason']})" for a in absent)
            + "."
        )
    if word_breaks:
        lines.append(UNVALIDATED)
    lines.append(NOT_REVIEWED)
    return lines


CONTRAST_RULE = (
    "Q1 margin_es = score_es(L2R) - score_es(PARD); Q2 = margin_es - margin_en; word breaks are "
    "PARD - L2R (positive = PARD worse). Labels: effect-first (decides) and no-first (printed); "
    "relevant = 95% CI lower bound above the relevance threshold (2 pp, 1 chrF++, none for word "
    "breaks); below δ = 90% CI inside ±δ (5 pp, 1 chrF++, 0.25 breaks per 100 words). Only "
    "FLORES+ decides, so no multiplicity correction; MGSM and IFEval are bounds or descriptive."
)


def contrast_md(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"# {title}",
        "",
        "| Scope | Question | Role | Estimate | 95% CI | 90% CI | SE | n | Relevant | "
        "Effect-first | No-first | Category |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        d = _digits(r["metric"])
        lines.append(
            f"| {r['scope']} | {r['question']} | {r['role']} | {_fmt(r['estimate'], d)} "
            f"{r['unit']} | {_ci(r['ci95_low'], r['ci95_high'], d)} | "
            f"{_ci(r['ci90_low'], r['ci90_high'], d)} | {_fmt(r['se'], d)} | {r['n_items']} | "
            f"{_fmt(r['relevant'])} | {r['label_effect_first']} | {r['label_no_first']} | "
            f"{r['category']}{' (' + r['label_reason'] + ')' if r['label_reason'] else ''} |"
        )
    if not rows:
        lines.append("| (no contrast: cells absent) |||||||||||| ")
    return lines


def write_table(out_dir: Path, name: str, columns, rows, md_lines: list[str]) -> None:
    write_csv(out_dir / f"{name}.csv", columns, rows)
    (out_dir / f"{name}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def _paths_for(sources, paths, cells, benches=None, roles=None) -> list[str]:
    used = {
        sources[key][0]
        for key in cells
        if (benches is None or key[0] in benches) and (roles is None or key[1] in roles)
    }
    return [paths[e].as_posix() for e in sorted(used)]


def write_all(
    out_dir: Path,
    result: Mapping[str, Any],
    *,
    sources,
    paths,
    cells,
    absent,
    cfg: K.Config,
    pard_ifeval: str,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pard_rule = (
        f" PARD IFEval cell: {pard_ifeval}-dllm-ifeval (--pard-ifeval {pard_ifeval}, §7 rule)."
    )
    qroles = (K.L2R, K.PARD)
    src_q = _paths_for(sources, paths, cells, roles=qroles)

    def ft(src, rule, wb=False):
        return footer(src, rule + pard_rule, absent, word_breaks=wb, cfg=cfg)

    write_table(
        out_dir,
        "scores",
        K.CONTRAST_COLUMNS,
        result["scores"],
        contrast_md("Q1 and Q2 on scores (L2R vs PARD)", result["scores"])
        + ft(src_q, CONTRAST_RULE + " Pooled MGSM + IFEval: resampled within benchmark."),
    )
    write_table(
        out_dir,
        "word_breaks",
        K.CONTRAST_COLUMNS,
        result["word_breaks"],
        contrast_md("Q1 and Q2 on word breaks per 100 words (PARD - L2R)", result["word_breaks"])
        + ft(
            src_q,
            CONTRAST_RULE + " (non_word + splice) / bw_words x 100, pooled, Zipf "
            "tau 1.5; IFEval pairs asking for another response language excluded.",
            wb=True,
        ),
    )
    write_table(
        out_dir,
        "ifeval_sensitivity",
        K.CONTRAST_COLUMNS,
        result["ifeval_sensitivity"],
        contrast_md(
            "IFEval sensitivity: scores without language-instruction pairs",
            result["ifeval_sensitivity"],
        )
        + ft(
            _paths_for(sources, paths, cells, ("mgsm", "ifeval"), qroles),
            CONTRAST_RULE + " Pairs with ifeval_has_language_instr true removed.",
        ),
    )
    src_c = _paths_for(sources, paths, cells, ("mgsm",), (K.PARD, K.PARD_REP))
    write_table(
        out_dir,
        "negative_control",
        K.CONTRAST_COLUMNS,
        result["negative_control"],
        contrast_md(
            "Negative control: MGSM PARD replicate (cp4) - PARD (cp3)", result["negative_control"]
        )
        + ft(
            src_c,
            "Replicate minus checkpoint 3, per language, score (pp) and word "
            "breaks; no predicted side ('differs' = 95% CI excludes 0). Expected: "
            "below δ.",
            wb=True,
        ),
    )

    dec = result["decomposition"]
    md = [
        "# Decomposition: G(PARD) = I + G(L2R)",
        "",
        "| Scope | n | G(PARD) | G(L2R) | I = Q2 | Identity gap | Share I / G(PARD) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in dec:
        md.append(
            f"| {r['scope']} | {r['n_items']} | {_fmt(r['g_pard'])} "
            f"{_ci(r['g_pard_ci95_low'], r['g_pard_ci95_high'])} | {_fmt(r['g_l2r'])} "
            f"{_ci(r['g_l2r_ci95_low'], r['g_l2r_ci95_high'])} | {_fmt(r['interaction'])} "
            f"{_ci(r['interaction_ci95_low'], r['interaction_ci95_high'])} | "
            f"{r['identity_gap']:.1e} ({'ok' if r['identity_ok'] else 'FAILED'}) | "
            f"{_fmt(r['share'])} {_ci(r['share_ci95_low'], r['share_ci95_high'])} |"
        )
    if not dec:
        md.append("| (no decomposition: cells absent) |||||||")
    write_table(
        out_dir,
        "decomposition",
        K.DECOMP_COLUMNS,
        dec,
        md
        + ft(
            _paths_for(sources, paths, cells, roles=(K.L2R, K.PARD, K.QWEN)),
            "G(X) = (en - es)_X - (en - es)_Qwen; I = Q2. Reported, not tested. Scores only (pp, "
            "chrF++); pairs present in all six cells; one draw shared by the three contrasts; the "
            "identity is checked on the estimate and every replicate. Share CI from the replicates "
            "with G(PARD) != 0.",
        ),
    )

    d = result["decision"]
    md = [
        "# Decision row (§6)",
        "",
        f"FLORES+ Q1 category: {d['flores_q1'] or 'absent'}; Q2 category: "
        f"{d['flores_q2'] or 'absent'}.",
        "",
        f"**Row {d['row']}.** Reading: {d['reading']}. Direction: {d['direction']}.",
    ]
    if d["word_break_row"]:
        md += [
            "",
            f"**Extra word-break row** (FLORES+ Spanish word-break margin present): "
            f"{d['word_break_reading']}.",
        ]
    else:
        md += [
            "",
            f"Extra word-break row: does not apply (FLORES+ Spanish word-break margin: "
            f"{d['flores_wb_q1'] or 'absent'}).",
        ]
    cols = tuple(d)
    write_table(
        out_dir,
        "decision",
        cols,
        [d],
        md
        + ft(
            _paths_for(sources, paths, cells, ("flores",), qroles),
            "§6 table keyed on the FLORES+ Q1 and Q2 effect-first categories; extra row when the "
            "FLORES+ word-break Q1 is present.",
            wb=True,
        ),
    )

    md = [
        "# Order x parallelism square",
        "",
        "| Benchmark | Lang | Cell | Score | n | Word breaks / 100 words | n |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result["square"]:
        md.append(
            f"| {r['benchmark']} | {r['lang']} | {K.ROLE_NAMES[r['role']]} | "
            f"{_fmt(r['score'], signed=False)} {r['unit']} | {r['n_score']} | "
            f"{_fmt(r['word_breaks_per_100'], 3, signed=False)} | {r['n_word_breaks']} |"
        )
    write_table(
        out_dir,
        "square",
        K.SQUARE_COLUMNS,
        result["square"],
        md
        + ft(
            _paths_for(sources, paths, cells, roles=K.SQUARE_ROLES),
            "Descriptive. Score: accuracy pp (MGSM, IFEval), corpus chrF++ (FLORES+); word breaks "
            "pooled, IFEval response-language exclusion.",
            wb=True,
        ),
    )

    md = [
        "# Output length per cell and language",
        "",
        "| Benchmark | Cell | Experiment | Lang | n | Generated tokens | Content tokens | "
        "Output words | Share truncated |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["lengths"]:
        md.append(
            f"| {r['benchmark']} | {K.ROLE_NAMES[r['role']]} | {r['experiment']} | {r['lang']} | "
            f"{r['n_items']} | {_fmt(r['mean_n_generated'], 1, signed=False)} | "
            f"{_fmt(r['mean_n_content'], 1, signed=False)} | "
            f"{_fmt(r['mean_out_words'], 1, signed=False)} | "
            f"{_fmt(r['share_truncated'], 3, signed=False)} |"
        )
    md += ["", K.TOKEN_IDENTITY_NOTE]
    write_table(
        out_dir,
        "lengths",
        K.LENGTH_COLUMNS,
        result["lengths"],
        md
        + ft(
            _paths_for(sources, paths, cells),
            "Descriptive. Means of n_generated, n_content and out_words; share of items with "
            "truncated true.",
        ),
    )
    (out_dir / "token_identity.md").write_text(
        "# Token identity, L2R vs PARD\n\n" + K.TOKEN_IDENTITY_NOTE + "\n\n" + NOT_REVIEWED + "\n",
        encoding="utf-8",
    )
    return sorted(out_dir.iterdir())


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pard-ifeval", required=True, choices=K.PARD_IFEVAL_CHOICES)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument(
        "--out-dir", type=Path, default=Path("results/comparison-final/checkpoint-4/tables")
    )
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--n-resamples", type=int, default=K.C.N_RESAMPLES)
    ap.add_argument("--seed", type=int, default=K.C.BOOT_SEED)
    args = ap.parse_args(argv)

    sources = K.cell_sources(args.pard_ifeval)
    rows, paths = load_experiments(args.results_dir, {e for e, _ in sources.values()})
    try:
        cells, absent = K.select_cells(rows, sources, allow_missing=args.allow_missing)
    except K.MissingCellError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cfg = K.Config(n_resamples=args.n_resamples, seed=args.seed)
    result = K.analyze(cells, sources, cfg)
    written = write_all(
        args.out_dir,
        result,
        sources=sources,
        paths=paths,
        cells=cells,
        absent=absent,
        cfg=cfg,
        pard_ifeval=args.pard_ifeval,
    )
    d = result["decision"]
    print(f"Decision row {d['row']}: {d['reading']}")
    if absent:
        print("Absent cells: " + ", ".join(f"{a['benchmark']}/{a['role']}" for a in absent))
    print(f"Wrote {len(written)} files to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
