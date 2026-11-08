"""R3 masked-word rule agreement under prediction noise (CPU only; loads a tokenizer, no weights).

Usage:
    uv run python scripts/word_rule_agreement.py --runs RUN_DIR... [--json OUT] \
        [--datasets-dir DIR]

For every decode step of every sample, recomputes the R3 word ids of the step's candidates from
their predicted tokens (recorded tok, else the rebuilt argmax) plus the canvas revealed so far,
and compares the same-word relation between candidates with the final output's `\\p{L}+` words.
Runs are grouped by model and revision (one tokenizer, read from the manifest's hf_id and
revision, cache first); prints one line per model@revision and language; --json writes the full
report. Definitions: `dllm_planners.analysis.word_rule_agreement`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dllm_planners.analysis.word_rule_agreement import word_rule_agreement
from dllm_planners.tokenization.piece_table import PieceTable
from dllm_planners.trace.io import read_manifest

ROOT = Path(__file__).resolve().parents[1]
SHOWN = (
    "samples",
    "steps",
    "pairs",
    "pair_agreement",
    "wrong_join_rate",
    "wrong_split_rate",
    "token_agreement",
    "share_steps_conflict_changed",
    "candidates_past_output",
    "candidates_ambiguous",
)

Resources = Callable[[dict[str, Any]], tuple[PieceTable, Any]]


def load_resources(manifest: dict[str, Any]) -> tuple[PieceTable, Any]:
    """Tokenizer of the run's model at its revision (HF cache first, then online) and its piece
    table padded to the logit width. Never loads weights."""
    import transformers

    from dllm_planners.models.qwen3_mdlm import ignoring_remote_imports
    from dllm_planners.models.registry import load_registry

    model = manifest["model"]
    entry = load_registry().get(model["key"], {})
    kwargs = {
        "revision": model["revision"],
        "trust_remote_code": bool(entry.get("trust_remote_code", False)),
    }
    with ignoring_remote_imports():
        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                model["hf_id"], local_files_only=True, **kwargs
            )
        except OSError:
            tokenizer = transformers.AutoTokenizer.from_pretrained(model["hf_id"], **kwargs)
    width = max(len(tokenizer), int(model["vocab_size"]))
    return PieceTable.from_tokenizer(tokenizer, vocab_size=width), tokenizer


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main(argv: list[str] | None = None, resources: Resources | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="run directories")
    parser.add_argument("--json", type=Path, help="write the full report here")
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=ROOT / "datasets",
        help="where <dataset name>.jsonl gives each item's language (default: datasets/)",
    )
    args = parser.parse_args(argv)
    load = resources or load_resources

    groups: dict[tuple[str, str, str], list[Path]] = {}
    manifests: dict[tuple[str, str, str], dict[str, Any]] = {}
    for run_dir in args.runs:
        if not (run_dir / "manifest.json").is_file():
            raise SystemExit(f"error: {run_dir} has no manifest.json")
        try:
            manifest = read_manifest(run_dir)
        except ValueError as err:
            raise SystemExit(f"error: {run_dir}: {err}") from err
        model = manifest["model"]
        key = (str(model["key"]), str(model["hf_id"]), str(model["revision"]))
        groups.setdefault(key, []).append(run_dir)
        manifests.setdefault(key, manifest)

    report: dict[str, Any] = {"models": {}}
    for key, run_dirs in groups.items():
        table, tokenizer = load(manifests[key])
        try:
            result = word_rule_agreement(run_dirs, table, tokenizer, datasets_dir=args.datasets_dir)
        except ValueError as err:
            raise SystemExit(f"error: {err}") from err
        report["models"][f"{key[0]}@{key[2]}"] = {"hf_id": key[1], "revision": key[2], **result}
        for lang, stats in result["by_language"].items():
            fields = "  ".join(f"{name}={_fmt(stats[name])}" for name in SHOWN)
            print(f"{key[0]}@{key[2][:12]}  {lang}  {fields}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8", newline="\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
