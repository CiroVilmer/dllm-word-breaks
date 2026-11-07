"""AR generate gate (CPU only, reads runs/): compare the outputs of two sets of AR runs.

Usage:
    uv run python scripts/ar_gate.py compare --margin M \
        --a <run_id_or_dir>... --b <run_id_or_dir>... \
        [--rep-a <run>... --rep-b <run>...] [--alpha 0.05] \
        [--dataset <dataset.jsonl>... --score --metric "<metric>,<filter>" | --list-metrics] \
        [--runs-dir runs] [--out results.json]

`--a` is the reference (loop engine, or hf-generate batch 1), `--b` the candidate (hf-generate
batch 1, or batch B). Runs are pooled by item id (one benchmark per run; ids are unique across
the benchmark datasets). `--rep-a/--rep-b` are two runs of the same batch-1 cell (arm G2): their
discordance is the run-to-run floor.

Decision (Ciro, 2026-11-02; analysis/ar_gate.py): accept B iff the one-sided Clopper-Pearson upper
bound (level --alpha) of the fraction of items whose outputs are not token-identical between A and
B is <= (the same fraction between the two repeat runs, 0 without them) + --margin, and, with
--score, the exact McNemar test on wins vs losses among items scored 0/1 in both runs does not
reject at --alpha. --margin has no default: a human fixes it before the gate runs (the proposal is
in the research note). Score changes are descriptive. Per-language lines are descriptive too.

--score uses lm-eval 0.4.13 through `scoring.lm_eval_replay.score_results` (each item's `task`,
`doc_id` and source revision come from --dataset); --metric names each task's per-sample 0/1 key,
repeatable as TASK_PREFIX=KEY so the pooled McNemar covers every benchmark (lm-eval 0.4.13 keys:
mgsm_native_cot=exact_match,flexible-extract; mmlu_prox_lite=exact_match,custom-extract;
ifeval=prompt_level_strict_acc,none). A prefix matches every task that starts with it, so
`ifeval=` covers `ifeval` (en) and `ifeval_es` (es): the gate pools both languages per model, on
purpose. --list-metrics prints the keys of the first scored task and exits. A task enters McNemar
whole or not at all: one value that is not 0/1 (FLORES chrF++) or a task without --metric drops
every item of that task, with a note. Tasks the scorer refuses (`UNSUPPORTED_TASKS`, empty since
IFEval_es became scorable) are left out with a note.
Research note: vault/10-research/investigations/2026-11-02-ar-generate-quality-path.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from dllm_planners.analysis.ar_gate import (  # noqa: E402
    by_language,
    decide,
    discordance,
    mcnemar,
)

REVISION = re.compile(r"@([0-9a-f]{40})")


def resolve_run(value: str, runs_dir: Path) -> Path:
    path = Path(value)
    if (path / "manifest.json").is_file():
        return path
    candidate = runs_dir / value
    if (candidate / "manifest.json").is_file():
        return candidate
    raise SystemExit(
        f"error: {value!r} is not a run directory (no manifest.json), nor under {runs_dir}"
    )


def load_runs(values, runs_dir: Path) -> tuple[dict, dict, list[str]]:
    """{item id: output_ids}, {item id: (result, manifest)} and the run dirs, pooled."""
    outputs, pairs, dirs = {}, {}, []
    for value in values or []:
        run_dir = resolve_run(value, runs_dir)
        dirs.append(str(run_dir))
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        for sample in sorted((run_dir / "samples").glob("*/result.json")):
            result = json.loads(sample.read_text(encoding="utf-8"))
            sid = result["sample_id"]
            if sid in outputs:
                raise SystemExit(f"error: item {sid} appears in two runs of the same side")
            outputs[sid] = result["output_ids"]
            pairs[sid] = (result, manifest)
    return outputs, pairs, dirs


def load_items(paths) -> dict:
    from dllm_planners.data.io import read_dataset

    items = {}
    for path in paths or []:
        for item in read_dataset(Path(path))[0]:
            items[item.id] = item
    return items


def score(pairs: dict, items: dict, metric: str | None, *, list_only: bool = False):
    """{item id: 0/1} for the items with a 0/1 value of their task's metric, plus notes.
    `metric` maps a task-name prefix to its per-sample key (`parse_metrics`); the longest prefix
    of each item's task wins."""
    from dllm_planners.scoring.lm_eval_replay import UNSUPPORTED_TASKS, score_results

    notes, correct = [], {}
    by_task: dict[tuple[str, str | None], list[str]] = {}
    for sid in pairs:
        item = items.get(sid)
        if item is None or item.task is None or item.doc_id is None:
            notes.append(f"{sid}: no task/doc_id in the given datasets; not scored")
            continue
        if item.task in UNSUPPORTED_TASKS:
            continue
        m = REVISION.search(item.source or "")
        by_task.setdefault((item.task, m.group(1) if m else None), []).append(sid)
    skipped = sorted(
        {items[s].task for s in pairs if s in items and items[s].task in UNSUPPORTED_TASKS}
    )
    if skipped:
        notes.append(f"tasks the scorer refuses, left out: {', '.join(skipped)}")
    for (task, revision), sids in sorted(by_task.items()):
        lookup = {(items[s].task, items[s].doc_id): s for s in sids}
        rows = score_results(
            task,
            [pairs[s] for s in sids],
            key=lambda t, doc_id, _doc, lk=lookup: lk[(t, doc_id)],
            revision=revision,
        )
        if list_only:
            print("\n".join(sorted(rows[0].scores)) if rows else "(no rows)")
            raise SystemExit(0)
        key = metric_for(task, metric)
        if key is None:
            notes.append(f"{task}: no --metric for this task; left out")
            continue
        values = {row.item_id: row.scores.get(key) for row in rows}
        bad = {i: v for i, v in values.items() if not (isinstance(v, bool) or v in (0, 1))}
        if bad:
            first = next(iter(bad.items()))
            notes.append(
                f"{task}: metric {key!r} is not 0/1 on {len(bad)} item(s) (e.g. {first[0]}: "
                f"{first[1]!r}); the whole task is left out of McNemar"
            )
            continue
        correct.update({i: int(v) for i, v in values.items()})
    return correct, notes


def parse_metrics(values) -> dict[str, str]:
    """`--metric` values: `TASK_PREFIX=KEY` (e.g. `mgsm_native_cot=exact_match,flexible-extract`)
    or a bare `KEY` for every task (prefix "")."""
    out = {}
    for value in values or []:
        prefix, sep, key = value.partition("=")
        out[prefix if sep else ""] = key if sep else value
    return out


def metric_for(task: str, metrics: dict[str, str]) -> str | None:
    matches = [p for p in metrics if task.startswith(p)]
    return metrics[max(matches, key=len)] if matches else None


def compare(args: argparse.Namespace) -> dict:
    out_a, pairs_a, dirs_a = load_runs(args.a, args.runs_dir)
    out_b, pairs_b, dirs_b = load_runs(args.b, args.runs_dir)
    only_a, only_b = sorted(set(out_a) - set(out_b)), sorted(set(out_b) - set(out_a))
    partial = bool(only_a or only_b)
    if partial and not args.allow_partial:
        raise SystemExit(
            f"error: the two sides hold different items ({len(out_a)} in --a, {len(out_b)} in "
            f"--b; {len(only_a)} only in --a, {len(only_b)} only in --b, e.g. "
            f"{(only_a or only_b)[:3]}): a run is unfinished or a run is missing. Finish the runs, "
            "or pass --allow-partial for a descriptive comparison (never ACCEPT)"
        )
    ab = discordance(out_a, out_b)
    rep = None
    if args.rep_a or args.rep_b:
        if not (args.rep_a and args.rep_b):
            raise SystemExit("error: --rep-a and --rep-b go together")
        rep_a = load_runs(args.rep_a, args.runs_dir)[0]
        rep_b = load_runs(args.rep_b, args.runs_dir)[0]
        extra = sorted(set(rep_b) - set(rep_a))
        if extra:  # the repeat runs a subset (G2: 20 items per language) of its partner
            raise SystemExit(
                f"error: --rep-b holds {len(extra)} item(s) that --rep-a lacks (e.g. {extra[:3]}): "
                "the repeat must be a subset of the run it repeats"
            )
        rep = discordance({i: rep_a[i] for i in rep_b}, rep_b)
    items = load_items(args.dataset)
    scores = notes = None
    correct_a = correct_b = {}
    if args.score or args.list_metrics:
        if not items:
            raise SystemExit("error: --score needs --dataset (task, doc_id and revision per item)")
        if args.score and not args.metric:
            raise SystemExit("error: --score needs --metric (see --list-metrics)")
        metrics = parse_metrics(args.metric)
        correct_a, notes_a = score(pairs_a, items, metrics, list_only=args.list_metrics)
        correct_b, notes_b = score(pairs_b, items, metrics)
        scores, notes = mcnemar(correct_a, correct_b), notes_a + notes_b
    decision = decide(ab, rep, margin=args.margin, alpha=args.alpha, scores=scores).__dict__
    decision["partial"] = partial
    if partial:  # --allow-partial: descriptive only
        decision["accept"] = False
    lang_of = {k: v.lang for k, v in items.items()} or None
    per_lang = {}
    common = sorted(set(out_a) & set(out_b))
    for lang, ids in sorted(by_language(common, lang_of).items()):
        d = discordance({i: out_a[i] for i in ids}, {i: out_b[i] for i in ids})
        entry = {
            "n": d.n,
            "discordant": d.discordant,
            "rate": d.rate,
            "first_divergence": d.quantiles(),
        }
        if scores is not None:
            mc = mcnemar(
                {i: correct_a[i] for i in ids if i in correct_a},
                {i: correct_b[i] for i in ids if i in correct_b},
            )
            entry["mcnemar"] = mc.__dict__
        per_lang[lang] = entry
    return {
        "rule": "accept iff CP upper bound of d_AB <= d_rep + margin, and McNemar p >= alpha",
        "inputs": {"a": dirs_a, "b": dirs_b, "rep_a": args.rep_a, "rep_b": args.rep_b},
        "pooled": {
            "n": ab.n,
            "identical": ab.identical,
            "discordant": ab.discordant,
            "rate": ab.rate,
            "first_divergence": ab.quantiles(),
            "discordant_items": ab.discordant_items,
        },
        "repeat": None
        if rep is None
        else {"n": rep.n, "discordant": rep.discordant, "rate": rep.rate},
        "mcnemar": None if scores is None else scores.__dict__,
        "by_language": per_lang,
        "decision": decision,
        "notes": notes or [],
        "only_in_a": only_a,
        "only_in_b": only_b,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compare", help="token discordance of B vs A, and the gate decision")
    c.add_argument("--a", nargs="+", required=True, help="reference runs (ids or directories)")
    c.add_argument("--b", nargs="+", required=True, help="candidate runs")
    c.add_argument("--rep-a", nargs="+", help="batch-1 run (G2 floor)")
    c.add_argument("--rep-b", nargs="+", help="its repeat")
    c.add_argument(
        "--margin",
        type=float,
        required=True,
        help="allowed discordance above the repeat floor (a fraction; fixed by a human before "
        "the gate; proposal in the research note)",
    )
    c.add_argument("--alpha", type=float, default=0.05)
    c.add_argument(
        "--allow-partial",
        action="store_true",
        help="compare even when --a and --b hold different items (shared items only); the "
        "decision is then labelled partial and is never ACCEPT",
    )
    c.add_argument("--dataset", nargs="+", help="dataset files of the runs (task, doc_id, lang)")
    c.add_argument("--score", action="store_true", help="score with lm-eval for McNemar")
    c.add_argument(
        "--metric",
        action="append",
        help='per-sample 0/1 key per task prefix, repeatable: "TASK_PREFIX=<metric>,<filter>" '
        '(a bare "<metric>,<filter>" applies to every task). A prefix matches every task starting '
        'with it: "ifeval=" covers ifeval (en) and ifeval_es (es), so McNemar pools both languages',
    )
    c.add_argument("--list-metrics", action="store_true")
    c.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    c.add_argument("--out", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    report = compare(args)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    d, p = report["decision"], report["pooled"]
    print(
        f"items {p['n']}, discordant {p['discordant']} ({p['rate']:.4f}), CP upper "
        f"{d['d_ab_upper']:.4f} vs threshold {d['threshold']:.4f} (repeat {d['d_rep']:.4f} + "
        f"margin {d['margin']}); McNemar p {d['mcnemar_p']}; "
        + ("PARTIAL (descriptive, never ACCEPT)" if d["partial"] else "")
        + ("" if d["partial"] else ("ACCEPT" if d["accept"] else "REJECT"))
    )
    if not args.out:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
