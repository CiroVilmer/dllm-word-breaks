"""Result tables of the Nemotron Spanish fine-tune (plan 2026-12-02, Task 10), from items.csv files
joined to the runs. CPU only: no model, no GPU (FLORES+ word breaks load the Hunspell dictionaries
from .cache/, `scripts/fetch_dictionaries.py`).

Usage:
    uv run python scripts/ft_report.py --items ITEMS.csv... --runs-dir runs --out-dir DIR \
        [--datasets-dir datasets] [--artifacts-root .] \
        [--audit-out DIR [--audit-key-dir artifacts/ft-es/eval-audit-key]] \
        [--audit-labels SHEET.csv --audit-key KEY.csv] \
        [--n-resamples 10000] [--seed 0] [--delta 0.05]

Rows are grouped by (benchmark, language); a table never pools them. Per group it writes, to
`--out-dir`, `<benchmark>-<lang>_side_by_side.csv` (M0, M1, M2 values with marginal 95% CIs),
`_differences.csv` (M1 - M0, M2 - M0, M2 - M1 with paired 95% CIs, denominators and, for accuracy,
the discordant items both ways), `_empty_outputs.csv` (empty counts and the all-item tokens per
forward), `_agreement.csv` (same extracted answer, identical output ids, against M0 and M2 against
M1), and when the cells exist `_e7.csv` (checkpoints against M0, with tokens seen), `_d2.csv` (the
confidence-scale operating points against M2), `_e2_points.csv` and `_e2_overlap.csv` (tau
curves; interpolation inside the overlapping tokens per forward only). MGSM-es also gets `q2.csv`
(the design §7 verdict, delta a proportion, with the unpaired items per arm) and MGSM-en
`mgsm-en_q3.csv` (forgetting against M0, the detection limit and the agreement). FLORES+ gets
`_flores_rescore.csv` and `_flores_differences.csv` (chrF++, word breaks and forwards per word on
the extracted translation).
It refuses (exit 1, nothing written) a model key or setting it does not recognise, cells of one
benchmark and language over different item sets, and a model key whose rows carry several base
revisions or adapter fingerprints (one registry key must be one model across every input).
Each (benchmark, language) group is validated on its own. An MGSM group needs M0, M1 and M2 (Q1,
Q2 and Q3 read all three): one that lacks an arm gets no tables. Any other group (FLORES+) lacking
an arm is reported with the arms it has (side by side, and the paired differences between the
arms present). Either way the group is printed as a warning and listed (with its missing arms and
whether it got tables) under `incomplete_groups` in `manifest.json`, and the other groups are still
written. Exit 0 when the MGSM-es core (M0, M1, M2) is complete, or when the inputs hold no MGSM-es
and at least one group was reported (FLORES+ alone, checkpoint 2); otherwise exit 1 (the tables of
the other groups are still written; with no reported group nothing is written).
`manifest.json` records git SHA and dirty flag, the inputs and their sha256s, seed, resamples and
delta.

`--audit-out DIR` writes the blinded MGSM-es audit sheet (every M2 / M1 discordant item and 20
concordant ones drawn with the seed) to DIR, and its key and inclusion probabilities to
`--audit-key-dir`, which must be ignored by git (the key un-blinds the sheet; never share or
commit it). `--audit-labels SHEET.csv --audit-key KEY.csv` read the labelled sheet back (labels
needed for both strata; a key drawn from other runs, other items.csv files or another
discordant set is refused) and add the human-corrected paired accuracy difference, its interval and
the resulting Q2 verdict next to the automatic one in `q2.csv`.
Definitions: `dllm_planners.analysis.ft_es`. Not reviewed by a human.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from dllm_planners.analysis import ft_es as F
from dllm_planners.analysis.items import LATE_COLUMNS, items_csv_has_columns, read_items_csv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KEY_DIR = ROOT / "artifacts" / "ft-es" / "eval-audit-key"
Q2_GROUP = ("mgsm", "es")
Q3_GROUP = ("mgsm", "en")
ARMS = ("M0", "M1", "M2")
ARM_REQUIRED_BENCHMARKS = ("mgsm",)  # Q1/Q2/Q3 read M0, M1 and M2 together
SRC_SHA = "_items_sha256"  # the items.csv each row came from (internal column)


def check_inputs(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Reasons to refuse before any table is written (`ft_es.check_cells`: an unrecognised model
    key or setting, cells of one group over different item sets). Missing arms are not a refusal
    of the whole input: see `incomplete_groups`."""
    return F.check_cells(rows)


def incomplete_groups(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], list[str]]:
    """Per (benchmark, language) group that lacks one of M0, M1, M2 at the core setting, the
    missing arms. Every group is validated on its own, so one language's missing arms never keep
    another language's tables from being written."""
    present: dict[tuple[str, str], set[str]] = {}
    for r in rows:
        present.setdefault((str(r["benchmark"]), str(r["lang"])), set()).add(F.cell_label(r))
    return {
        g: [a for a in ARMS if a not in labels]
        for g, labels in sorted(present.items())
        if any(a not in labels for a in ARMS)
    }


def dropped_groups(
    incomplete: Mapping[tuple[str, str], Any],
) -> set[tuple[str, str]]:
    """The incomplete groups that get no tables: the MGSM ones. Another benchmark's group is
    reported with the arms it has."""
    return {g for g in incomplete if g[0] in ARM_REQUIRED_BENCHMARKS}


def exit_ok(
    groups: Sequence[tuple[str, str]],
    dropped: Iterable[tuple[str, str]],
    reported: Iterable[tuple[str, str]],
) -> bool:
    """Whether the run counts as delivered: the MGSM-es core (M0, M1, M2) is complete, or the
    inputs hold no MGSM-es at all and at least one group was reported (checkpoint 2's FLORES+,
    possibly with an arm missing)."""
    if Q2_GROUP in groups:
        return Q2_GROUP not in set(dropped)
    return bool(set(reported))


def q2_inputs(rows: Sequence[Mapping[str, Any]], inputs: Sequence[Mapping[str, Any]]) -> list:
    """The items.csv files that hold the MGSM-es M1 and M2 rows (what an audit key belongs to)."""
    shas = {
        r[SRC_SHA]
        for r in rows
        if (r["benchmark"], r["lang"]) == Q2_GROUP and F.cell_label(r) in ("M1", "M2")
    }
    return [dict(x) for x in inputs if x["sha256"] in shas]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_table(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """UTF-8 CSV; columns = every key in first-seen order; null -> empty."""
    columns = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(columns)
        for r in rows:
            writer.writerow([_cell(r.get(c)) for c in columns])
    tmp.replace(path)
    return path


def _versions() -> dict[str, Any]:
    out: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "sacrebleu", "dllm-planners"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _pairs(present: set[str]) -> list[tuple[str, str]]:
    return [(a, b) for a, b in F.DEFAULT_PAIRS if a in present and b in present]


def report_group(
    bench: str,
    lang: str,
    joined: list[dict[str, Any]],
    out_dir: Path,
    *,
    artifacts_root: Path,
    kw: dict[str, Any],
    delta: float,
) -> tuple[list[Path], dict[str, Any] | None]:
    """Write one (benchmark, language) group's tables; return the paths and the Q2 row (MGSM-es)."""
    prefix = f"{bench}-{lang}"
    written: list[Path] = []
    labels = {F.cell_label(r) for r in joined}
    arms = [a for a in ARMS if a in labels]
    core = [r for r in joined if F.cell_label(r) in arms]
    metrics = F.FLORES_METRICS if bench == "flores" else F.MGSM_METRICS
    pairs = _pairs(set(arms))

    def out(name: str, rows: Sequence[Mapping[str, Any]]) -> None:
        if rows:
            written.append(write_table(out_dir / f"{prefix}_{name}.csv", rows))

    out("side_by_side", F.side_by_side(core, arms, metrics, **kw))
    out("differences", F.differences(core, pairs, metrics, **kw))
    out("empty_outputs", F.empty_output_sensitivity(core, pairs, **kw))
    agree = []
    for base, other in [p[::-1] for p in pairs]:
        rows_b = [r for r in core if F.cell_label(r) == base]
        rows_o = [r for r in core if F.cell_label(r) == other]
        agree.append({"base": base, "other": other, **F.agreement(rows_b, rows_o)})
    out("agreement", agree)
    q2_row = None
    if (bench, lang) == Q2_GROUP:
        q2_row = F.q2(joined, delta=delta, **kw)
    if (bench, lang) == Q3_GROUP:
        out("q3", F.q3(joined, delta=delta, **kw))
    if any("-p" in label and "@" not in label for label in labels):
        out("e7", F.e7_table(joined, artifacts_root=artifacts_root, **kw))
    if any("@cs" in label for label in labels):
        out("d2", F.d2_table(joined, **kw))
    if any("@tau" in label for label in labels):
        curves = F.e2_curves(joined, **kw)
        out("e2_points", curves["points"])
        out("e2_overlap", curves["overlap"])
    if bench == "flores":
        items = F.flores_items(core)
        out("flores_rescore", F.flores_rescore(core, items=items, **kw))
        out("flores_differences", F.flores_differences(items, pairs, **kw))
    return written, q2_row


def add_audit_correction(
    q2_row: dict[str, Any],
    audit: F.AuditLabels,
    joined: Sequence[Mapping[str, Any]],
    inputs: Sequence[Mapping[str, Any]],
    kw: dict[str, Any],
    delta: float,
) -> dict[str, Any]:
    """The corrected Q2 columns; ValueError when the key does not belong to these rows."""
    if (audit.a, audit.b) != ("M2", "M1"):
        raise ValueError(f"the audit key compares {audit.a} - {audit.b}, Q2 needs M2 - M1")
    recorded = sum(int(s["population"]) for s in audit.inclusion.values())
    if recorded != q2_row["acc_n_paired"]:
        raise ValueError(
            f"the audit key covers {recorded} paired items, the rows {q2_row['acc_n_paired']}"
        )
    F.check_audit_key(audit, joined, inputs=inputs)
    est, (lo, hi) = F.audit_corrected_difference(
        audit.labels, audit.inclusion, n_resamples=kw["n_resamples"], seed=kw["seed"]
    )
    tpf_ci = (q2_row["tpf_ci_lo"], q2_row["tpf_ci_hi"])
    return {
        **q2_row,
        "acc_difference_human_corrected": est,
        "acc_ci_lo_human_corrected": lo,
        "acc_ci_hi_human_corrected": hi,
        "verdict_human_corrected": F.q2_verdict(tpf_ci, (lo, hi), delta),
        "audit_labels": len(audit.labels),
        "extraction_disagreements_m1": audit.extraction_disagreements["M1"],
        "extraction_disagreements_m2": audit.extraction_disagreements["M2"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--items", type=Path, nargs="+", required=True)
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--datasets-dir", type=Path, default=ROOT / "datasets")
    ap.add_argument("--artifacts-root", type=Path, default=ROOT, help="adapter paths resolve here")
    ap.add_argument("--audit-out", type=Path)
    ap.add_argument("--audit-key-dir", type=Path, default=DEFAULT_KEY_DIR)
    ap.add_argument("--audit-labels", type=Path)
    ap.add_argument("--audit-key", type=Path)
    ap.add_argument("--n-resamples", type=int, default=F.N_RESAMPLES)
    ap.add_argument("--seed", type=int, default=F.SEED)
    ap.add_argument("--delta", type=float, default=F.DELTA)
    args = ap.parse_args(argv)
    if not 0.0 < args.delta < 1.0:  # also refuses nan
        ap.error(f"--delta is a proportion in (0, 1) (0.05 = 5 pp), got {args.delta!r}")
    if (args.audit_labels is None) != (args.audit_key is None):
        ap.error("--audit-labels and --audit-key go together")

    rows: list[dict[str, Any]] = []
    inputs = []
    for path in args.items:
        if not items_csv_has_columns(path, LATE_COLUMNS):
            print(f"{path}: no {', '.join(LATE_COLUMNS)} columns; rebuild it", file=sys.stderr)
            return 1
        file_rows = read_items_csv(path)
        sha = _sha256(path)
        rows += [{**r, SRC_SHA: sha} for r in file_rows]
        inputs.append({"path": str(path), "sha256": sha, "rows": len(file_rows)})
    problems = check_inputs(rows)
    if problems:
        for p in problems:
            print(f"refused: {p}", file=sys.stderr)
        return 1
    try:
        joined = F.join_rows(rows, args.runs_dir, datasets_dir=args.datasets_dir)
    except ValueError as err:
        print(f"refused: {err}", file=sys.stderr)
        return 1
    incomplete = incomplete_groups(rows)
    all_groups = sorted({(str(r["benchmark"]), str(r["lang"])) for r in rows})
    dropped = dropped_groups(incomplete)
    for (bench, lang), missing in incomplete.items():
        what = (
            "no tables for it"
            if (bench, lang) in dropped
            else "reporting the arms it has and the differences between them"
        )
        print(
            f"warning: {bench}-{lang} is incomplete (no {', '.join(missing)} cell): {what}",
            file=sys.stderr,
        )
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in joined:
        g = (str(r["benchmark"]), str(r["lang"]))
        if g not in dropped:
            groups.setdefault(g, []).append(r)
    if not groups:
        print("refused: no (benchmark, language) group holds M0, M1 and M2", file=sys.stderr)
        return 1

    kw = {"n_resamples": args.n_resamples, "seed": args.seed}
    written: list[Path] = []
    q2_row = None
    reported: set[tuple[str, str]] = set()
    for (bench, lang), g in sorted(groups.items()):
        paths, q = report_group(
            bench, lang, g, args.out_dir, artifacts_root=args.artifacts_root, kw=kw,
            delta=args.delta,
        )  # fmt: skip
        written += paths
        q2_row = q2_row or q
        if paths:
            reported.add((bench, lang))
    delivered = exit_ok(all_groups, dropped, reported)

    audit_record: dict[str, Any] = {}
    q2_rows = groups.get(Q2_GROUP, [])
    if args.audit_out is not None:
        if not q2_rows:
            print("--audit-out: no complete MGSM-es group (M0, M1, M2)", file=sys.stderr)
            return 1
        paths = F.export_eval_audit(
            q2_rows, "M2", "M1", seed=args.seed, out_dir=args.audit_out,
            key_dir=args.audit_key_dir, inputs=q2_inputs(rows, inputs),
        )  # fmt: skip
        audit_record["export"] = {
            "sheet": str(paths.sheet),
            "sheet_sha256": _sha256(paths.sheet),
            "key": str(paths.key),
            "inclusion_sha256": _sha256(paths.inclusion),
            "inclusion": json.loads(paths.inclusion.read_text("utf-8")),
        }
        print(f"{paths.sheet}: blinded audit sheet; key {paths.key} (never share or commit it)")
    if args.audit_labels is not None:
        if q2_row is None:
            print("--audit-labels: no Q2 (MGSM-es M1 and M2 rows)", file=sys.stderr)
            return 1
        try:
            audit = F.read_audit_labels(args.audit_labels, args.audit_key)
            q2_row = add_audit_correction(
                q2_row, audit, q2_rows, q2_inputs(rows, inputs), kw, args.delta
            )
        except ValueError as err:
            print(f"refused: {err}", file=sys.stderr)
            return 1
        audit_record["labels"] = {
            "sheet": str(args.audit_labels),
            "sheet_sha256": _sha256(args.audit_labels),
            "key_sha256": _sha256(args.audit_key),
            "inclusion_sha256": _sha256(args.audit_key.parent / F.AUDIT_INCLUSION_NAME),
        }
    if q2_row is not None:
        written.append(write_table(args.out_dir / "q2.csv", [q2_row]))
        line = f"Q2: {q2_row['verdict']}"
        if "verdict_human_corrected" in q2_row:
            line += f" (human-corrected: {q2_row['verdict_human_corrected']})"
        print(line)

    from dllm_planners.trace.manifest import git_info

    datasets = {str(r["dataset"]): r.get("dataset_sha") for r in rows}
    manifest = {
        "kind": "ft-es-report",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "argv": list(argv) if argv is not None else sys.argv[1:],
        "git": git_info(),
        "inputs": {"items": inputs, "runs_dir": str(args.runs_dir), "datasets": datasets},
        "seed": args.seed,
        "n_resamples": args.n_resamples,
        "delta": args.delta,
        "verdict_decimals": F.VERDICT_DECIMALS,
        "incomplete_groups": [
            {
                "benchmark": b,
                "lang": lg,
                "group": f"{b}-{lg}",
                "missing_arms": missing,
                "tables": "partial" if (b, lg) in reported else "none",
            }
            for (b, lg), missing in incomplete.items()
        ],
        "exit_ok": delivered,
        "audit": audit_record or None,
        "outputs": [p.name for p in written],
        "versions": _versions(),
        "machine": {"platform": platform.platform()},
        "reviewed_by_human": False,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for p in written:
        print(f"wrote {p}")
    if not delivered:
        gone = ", ".join(f"{b}-{lg}" for (b, lg) in sorted(incomplete)) or "none"
        print(
            f"refused: the MGSM-es core (M0, M1, M2) is required when MGSM-es is present, "
            f"otherwise at least one group must be reported (incomplete: {gone}). Tables of the "
            "other groups were written; see incomplete_groups in manifest.json",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
