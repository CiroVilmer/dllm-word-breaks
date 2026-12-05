"""From an AR-mode generation run to training examples (design §4, "Filtros"; plan Task 4): the
ordered filter, the train / val writer and reader, and the blinded audit sheet of the math
extractor.

Input: a bench run of `nemotron-labs-diffusion-3b-ar` over the prompt set of `training.prompts`
(`configs/experiments/ft-es-gen.yaml`), one `runs/<run_id>/samples/<item id>/result.json` per
item. `output_ids` there are the generated ids, cut after the first stop token, inclusive
(`decoding/stop.py`); `prompt_ids` are the ids the bench fed the model (the chat template,
`add_special_tokens=False`), which training reuses verbatim.

**Filter order** (Global Constraints; design §4), first match wins, one reason per sample:
1. `too_long`: len(prompt_ids) + len(output) > `max_len` (1024), where the output runs up to and
   including the first EOS (11), or is the whole `output_ids` when there is none. Checked before
   any EOS handling, so an output that is both too long and capped counts as `too_long`;
2. `capped`: no EOS in `output_ids` (the 512-token cap hit). An EOS is never appended. A genuine
   EOS generated exactly at token 512 is accepted and goes on to the next filters; the rule reads
   the ids, not `stopped_by`;
3. `empty`: the decoded text before the first EOS is empty after `strip()` (ruling R13);
4. `not_spanish` (both sources): the `language_fidelity@1` rule on the text it scores (the output
   before the first stop token with special-token strings blanked, `sample_scoring.sample_text`),
   primary reading `strip_math`: every line of >= 5 words is fastText `es` with probability
   > 0.3. An output with no such line cannot be identified; the filter rejects it as
   `not_spanish` too (counted apart as `not_spanish_unidentified`). That choice is ours, not the
   design's [decision of this task, pending human review];
5. `wrong_answer` (math only): `scoring.extractors.final_answer` of the text before the first EOS
   is not `same_number` as the item's gold. The extractor is unvalidated against human labels
   (hence `export_audit`); a kept math example is "correct according to `final_answer`", not
   verified correct.
Nothing is ever truncated (`truncated` is always 0 in the counts, recorded so the claim is
checkable). A kept sample becomes a `TrainExample` whose `target_ids` are `output_ids` up to and
including the first EOS.

**Files.** `write_train` writes `train-<tag>.jsonl` and `val-<tag>.jsonl` (rows sorted by id,
compact sorted-key JSON) and next to each a `<file>.sha256` sidecar in `sha256sum` format;
`read_train` verifies the sidecar before reading. The val file is the frozen input of D2b and of
the fixed validation. They live under `datasets/ft-es/` (gitignored): never commit them.

**Audit** (design §4, "Auditoría del extractor", before training): `export_audit` draws, with a
seeded RNG, up to `n` kept math samples and up to `n` math samples rejected as `wrong_answer`
(the extractor's two verdicts; samples rejected earlier never reached it), shuffles them together
and writes a blinded `sheet.csv` (row id, question, output text, empty `human_answer`) and, in a
separate folder, `key.csv` (item id, split, status, gold, extracted answer). The key un-blinds the
sheet: keep it in a gitignored folder, never share it with labellers, never commit it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dllm_planners.data.io import dataset_sha256
from dllm_planners.data.schema import DatasetItem
from dllm_planners.metrics.language_fidelity import PRIMARY, score_text
from dllm_planners.metrics.lid import Identifier
from dllm_planners.metrics.sample_scoring import sample_text
from dllm_planners.scoring.extractors import final_answer, same_number
from dllm_planners.trace import io as trace_io
from dllm_planners.training.prompts import SOURCE_GSM, SOURCES

EOS_ID = 11
MAX_LEN = 1024
REASONS = ("too_long", "capped", "empty", "not_spanish", "wrong_answer")
SPLITS = ("train", "val")
KEPT = "kept"
AUDIT_STATUSES = (KEPT, "wrong_answer")
SHEET_FIELDS = ["row_id", "question", "output_text", "human_answer"]
KEY_FIELDS = ["row_id", "item_id", "split", "source", "status", "gold_answer", "extracted_answer"]
AUDIT_INSTRUCTIONS = (
    "For each row, read output_text (a model's answer to the question) and fill human_answer "
    "with the final numeric answer the output commits to (digits only, no currency symbol). "
    "Write `none` if the output gives no final answer. Do not judge whether it is correct. "
    "Leave it blank only if you have not labelled the row yet.\n"
)


@dataclass(frozen=True)
class TrainExample:
    id: str
    split: str
    source: str
    prompt_ids: list[int]
    target_ids: list[int]


@dataclass(frozen=True)
class Decision:
    """The filter's verdict on one sample. `reason` is None for a kept one (then `example` is
    set). `text` is the decoded output before the first EOS; `extracted` is `final_answer` of it
    for math items (None otherwise or when nothing is extracted)."""

    id: str
    split: str
    source: str
    reason: str | None
    text: str
    question: str
    gold: str | None
    extracted: float | None
    example: TrainExample | None


@dataclass(frozen=True)
class FilterResult:
    kept: list[Decision]
    rejected: list[Decision]
    counts: dict[str, Any]

    @property
    def examples(self) -> list[TrainExample]:
        return [d.example for d in self.kept if d.example is not None]


def _gold(answer: str | None, item_id: str) -> float:
    try:
        return float(str(answer))
    except ValueError:
        raise ValueError(f"math item {item_id!r}: gold answer {answer!r} is not a number") from None


def _item_meta(item: DatasetItem) -> tuple[str, str]:
    if len(item.tags) < 2 or item.tags[0] not in SOURCES or item.tags[1] not in SPLITS:
        raise ValueError(f"item {item.id!r}: tags must be (source, split), got {item.tags!r}")
    return item.tags[0], item.tags[1]


def _is_spanish(text: str, identifier: Identifier) -> tuple[bool, bool]:
    """(passes, identified): the `language_fidelity@1` primary reading, expected `es`."""
    scored = score_text(text, "es", identifier, reading=PRIMARY)
    if scored["skipped"]:
        return False, False
    return bool(scored["response_pass"]), True


def decide(
    result: Mapping[str, Any],
    item: DatasetItem,
    *,
    identifier: Identifier,
    mask_id: int,
    eos_id: int = EOS_ID,
    max_len: int = MAX_LEN,
) -> tuple[Decision, dict[str, bool]]:
    """The verdict on one result.json dict, and flags for the counts (`no_eos`,
    `unidentified`)."""
    source, split = _item_meta(item)
    prompt_ids = [int(i) for i in result["prompt_ids"]]
    output_ids = [int(i) for i in result["output_ids"]]
    has_eos = eos_id in output_ids
    target = output_ids[: output_ids.index(eos_id) + 1] if has_eos else output_ids
    st = sample_text(result, {"model": {"stop_ids": [eos_id], "mask_id": mask_id}})
    text = st.raw_text
    is_math = source == SOURCE_GSM
    gold = item.answer if is_math else None
    extracted = final_answer(text) if is_math else None
    flags = {"no_eos": not has_eos, "unidentified": False}

    reason: str | None = None
    if len(prompt_ids) + len(target) > max_len:
        reason = "too_long"
    elif not has_eos:
        reason = "capped"
    elif not text.strip():
        reason = "empty"
    else:
        spanish, identified = _is_spanish(st.text, identifier)
        if not spanish:
            reason = "not_spanish"
            flags["unidentified"] = not identified
        elif is_math and not same_number(extracted, _gold(gold, item.id)):
            reason = "wrong_answer"
    example = None
    if reason is None:
        example = TrainExample(item.id, split, source, prompt_ids, list(target))
    decision = Decision(
        id=item.id,
        split=split,
        source=source,
        reason=reason,
        text=text,
        question=item.text,
        gold=gold,
        extracted=extracted,
        example=example,
    )
    return decision, flags


def _empty_counts() -> dict[str, Any]:
    return {
        "items": 0,
        "samples": 0,
        "missing": 0,
        "kept": 0,
        "kept_by_split": dict.fromkeys(SPLITS, 0),
        "rejected": Counter(),
        "no_eos": 0,
        "truncated": 0,  # never: the filter rejects, it does not cut
        "not_spanish_unidentified": 0,
        "prompt_tokens": 0,
        "target_tokens": 0,
    }


def filter_run(
    run_dir: Path,
    items: Sequence[DatasetItem] | Mapping[str, DatasetItem],
    *,
    identifier: Identifier,
    eos_id: int = EOS_ID,
    max_len: int = MAX_LEN,
) -> FilterResult:
    """Apply the ordered filter (module doc) to every sample of `run_dir`. `items` is the prompt
    set the run decoded; a run whose manifest records another dataset sha256, a sample with no
    item, or a manifest whose stop ids lack `eos_id` is refused (ValueError). Items with no
    sample are counted as `missing` (a partial run)."""
    run_dir = Path(run_dir)
    by_id = dict(items) if isinstance(items, Mapping) else {i.id: i for i in items}
    manifest = trace_io.read_manifest(run_dir)
    model = manifest["model"]
    if eos_id not in model["stop_ids"]:
        raise ValueError(f"{run_dir}: stop ids {model['stop_ids']} do not include EOS {eos_id}")
    recorded = (manifest.get("dataset") or {}).get("sha256")
    expected = dataset_sha256(list(by_id.values()))
    if recorded is not None and recorded != expected:
        raise ValueError(
            f"{run_dir}: the run's dataset sha256 {recorded} is not the given prompt set's "
            f"{expected}"
        )
    sample_dirs = sorted(p.parent for p in (run_dir / "samples").glob("*/result.json"))
    unknown = [d.name for d in sample_dirs if d.name not in by_id]
    if unknown:
        raise ValueError(f"{run_dir}: samples with no item in the prompt set: {unknown[:5]}")

    counts = {src: _empty_counts() for src in SOURCES}
    for item in by_id.values():
        counts[_item_meta(item)[0]]["items"] += 1
    kept: list[Decision] = []
    rejected: list[Decision] = []
    for sdir in sample_dirs:
        result = trace_io.read_result(sdir)
        item = by_id[sdir.name]
        decision, flags = decide(
            result,
            item,
            identifier=identifier,
            mask_id=model["mask_id"],
            eos_id=eos_id,
            max_len=max_len,
        )
        c = counts[decision.source]
        c["samples"] += 1
        c["no_eos"] += flags["no_eos"]
        c["not_spanish_unidentified"] += flags["unidentified"]
        if decision.reason is None:
            assert decision.example is not None
            kept.append(decision)
            c["kept"] += 1
            c["kept_by_split"][decision.split] += 1
            c["prompt_tokens"] += len(decision.example.prompt_ids)
            c["target_tokens"] += len(decision.example.target_ids)
        else:
            rejected.append(decision)
            c["rejected"][decision.reason] += 1
    for c in counts.values():
        c["missing"] = c["items"] - c["samples"]
        c["rejected"] = {r: c["rejected"][r] for r in REASONS if c["rejected"][r]}
    summary = {
        "reasons": list(REASONS),
        "eos_id": eos_id,
        "max_len": max_len,
        "lid_reading": PRIMARY,
        "n_samples": len(sample_dirs),
        "n_kept": len(kept),
        "n_rejected": len(rejected),
        "n_missing": sum(c["missing"] for c in counts.values()),
        "by_source": counts,
    }
    return FilterResult(kept, rejected, summary)


# ---------------------------------------------------------------- train / val files


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def _row(ex: TrainExample) -> str:
    obj = {
        "id": ex.id,
        "split": ex.split,
        "source": ex.source,
        "prompt_ids": list(ex.prompt_ids),
        "target_ids": list(ex.target_ids),
    }
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_train(examples: Iterable[TrainExample], out_dir: Path, *, tag: str = "v1") -> list[Path]:
    """`train-<tag>.jsonl` and `val-<tag>.jsonl` (by split, sorted by id) with sha256 sidecars;
    refuses to overwrite either file (FileExistsError). Returns [train path, val path]."""
    out_dir = Path(out_dir)
    examples = sorted(examples, key=lambda e: e.id)
    ids = [e.id for e in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate example ids")
    paths = [out_dir / f"{split}-{tag}.jsonl" for split in SPLITS]
    for path in paths:
        for p in (path, _sidecar(path)):
            if p.exists():
                raise FileExistsError(f"{p} exists; the training files are frozen")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, path in zip(SPLITS, paths, strict=True):
        data = "".join(_row(e) + "\n" for e in examples if e.split == split).encode("utf-8")
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        _sidecar(path).write_bytes(f"{digest}  {path.name}\n".encode())
    return paths


def read_train(path: Path, *, eos_id: int = EOS_ID) -> list[TrainExample]:
    """Read a file of `write_train` after checking its sha256 sidecar. Every row must carry the
    file's split, and its target must end in its only EOS."""
    path = Path(path)
    sidecar = _sidecar(path)
    if not sidecar.is_file():
        raise ValueError(f"{path}: no sha256 sidecar {sidecar.name}")
    digest, name = sidecar.read_text("utf-8").split()
    if name != path.name or sha256_file(path) != digest:
        raise ValueError(f"{path}: sha256 does not match {sidecar.name}")
    split = path.name.split("-", 1)[0]
    if split not in SPLITS:
        raise ValueError(f"{path}: the file name must start with one of {SPLITS}")
    out = []
    for lineno, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        obj = json.loads(line)
        ex = TrainExample(
            id=obj["id"],
            split=obj["split"],
            source=obj["source"],
            prompt_ids=[int(i) for i in obj["prompt_ids"]],
            target_ids=[int(i) for i in obj["target_ids"]],
        )
        if ex.split != split:
            raise ValueError(f"{path}:{lineno}: split {ex.split!r} in a {split} file")
        if not ex.target_ids or ex.target_ids[-1] != eos_id or ex.target_ids.count(eos_id) != 1:
            raise ValueError(f"{path}:{lineno}: target must end in its only EOS {eos_id}")
        out.append(ex)
    return out


# ---------------------------------------------------------------- extractor audit


def audit_pools(
    kept: Iterable[Decision], rejected: Iterable[Decision]
) -> dict[str, list[Decision]]:
    """The math samples the extractor judged: kept, and rejected as `wrong_answer`; by id."""
    pools: dict[str, list[Decision]] = {s: [] for s in AUDIT_STATUSES}
    for d in kept:
        if d.source == SOURCE_GSM:
            pools[KEPT].append(d)
    for d in rejected:
        if d.source == SOURCE_GSM and d.reason == "wrong_answer":
            pools["wrong_answer"].append(d)
    return {s: sorted(p, key=lambda d: d.id) for s, p in pools.items()}


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return str(int(value)) if float(value).is_integer() else repr(value)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_audit(
    kept: Iterable[Decision],
    rejected: Iterable[Decision],
    *,
    n: int = 50,
    seed: int = 0,
    out_dir: Path,
    key_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Blinded `out_dir/sheet.csv` (+ INSTRUCTIONS.txt) and `key_dir/key.csv` (default
    `<out_dir>-key/`), math only: up to `n` kept and up to `n` `wrong_answer` samples drawn with
    `random.Random(seed)`, shuffled together. Refuses existing files and a key folder equal to
    the sheet's. Returns (sheet path, key path)."""
    out_dir = Path(out_dir)
    key_dir = Path(key_dir) if key_dir is not None else out_dir.with_name(out_dir.name + "-key")
    if key_dir.resolve() == out_dir.resolve():
        raise ValueError("key.csv must go to a folder apart from the sheet's")
    rng = random.Random(seed)
    picked: list[tuple[str, Decision]] = []
    for status, pool in audit_pools(kept, rejected).items():
        picked += [(status, d) for d in rng.sample(pool, min(n, len(pool)))]
    rng.shuffle(picked)
    sheet, key = [], []
    for k, (status, d) in enumerate(picked):
        row_id = f"r{k:03d}"
        sheet.append(
            {"row_id": row_id, "question": d.question, "output_text": d.text, "human_answer": ""}
        )
        key.append(
            {
                "row_id": row_id,
                "item_id": d.id,
                "split": d.split,
                "source": d.source,
                "status": status,
                "gold_answer": d.gold or "",
                "extracted_answer": _fmt(d.extracted),
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)
    sheet_path, key_path = out_dir / "sheet.csv", key_dir / "key.csv"
    _write_csv(sheet_path, SHEET_FIELDS, sheet)
    _write_csv(key_path, KEY_FIELDS, key)
    (out_dir / "INSTRUCTIONS.txt").write_text(AUDIT_INSTRUCTIONS, encoding="utf-8")
    return sheet_path, key_path


def _read_csv(path: Path, what: str) -> dict[str, dict[str, str]]:
    """Rows by row_id. Also reads a sheet saved back by a Spanish-locale spreadsheet: a UTF-8
    BOM, and `;` as the delimiter when the header line uses it and has no comma."""
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        header = fh.readline()
        fh.seek(0)  # resets the decoder: utf-8-sig skips the BOM again
        delimiter = ";" if ";" in header and "," not in header else ","
        rows = list(csv.DictReader(fh, delimiter=delimiter))
    if rows and "row_id" not in rows[0]:
        raise ValueError(f"the {what} has no row_id column (header {header.strip()!r})")
    ids = [r.get("row_id", "") for r in rows]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"the {what} repeats row ids {dup[:5]}")
    return {r["row_id"]: r for r in rows}


def _norm_text(text: str) -> str:
    """Whitespace-insensitive form of a cell, so a spreadsheet's line endings and trims match."""
    return " ".join(text.split())


def score_audit(
    sheet_path: Path,
    key_path: Path,
    *,
    max_false_accept_rate: float = 0.10,
    manifest: Mapping[str, Any] | None = None,
    questions: Mapping[str, str] | None = None,
    original: Path | None = None,
) -> dict[str, Any]:
    """Un-blind a labelled extractor sheet (`export_audit`) through its key. Per stratum, on the
    labelled rows: a `kept` row whose human answer is not the gold one is a false accept (a wrong
    answer in the training data); a `wrong_answer` row whose human answer is the gold one is a
    false reject (good data lost). Rows whose human answer differs from the extractor's are
    extraction disagreements, counted apart (`none` against nothing extracted agrees).
    `verdict`: `incomplete` while any row is unlabelled, else `block` when false accepts over
    labelled kept rows exceed `max_false_accept_rate` (Ciro, 2026-12-04: 0.10, i.e. more than 5
    of 50), else `pass`. Human answers follow the sheet's INSTRUCTIONS.txt: digits with '.' as
    the decimal mark, or `none`; anything ambiguous is refused.

    Binding checks (every export names its rows r000.., so row ids alone cannot tell two exports
    apart): with `manifest` (the export's audit.manifest.json) the key must be the file that
    export wrote (its sha256) and hold the drawn count of each stratum; with `questions` (item id
    -> prompt text of the dataset the export read) each sheet row's question must be the text of
    the item the key names for that row; with `original` (the unlabelled sheet.csv the export
    wrote, checked against the manifest's sha256 when both are given) each labelled row's
    question and output must be the original row's, so labels moved to another output (a sort of
    some columns in a spreadsheet) are refused. A key with no kept row is refused: it cannot judge
    false accepts."""
    import math

    from dllm_planners.analysis.ft_es import _human_answer
    from dllm_planners.scoring.extractors import wilson_ci

    rate = float(max_false_accept_rate)
    if math.isnan(rate) or not 0.0 <= rate <= 1.0:
        raise ValueError(f"max_false_accept_rate must be in [0, 1], got {max_false_accept_rate!r}")
    if manifest is not None:
        want = (manifest.get("files") or {}).get("key.csv")
        if want != sha256_file(key_path):
            raise ValueError(
                f"{key_path} is not the key this export wrote (its sha256 differs from the "
                "manifest's key.csv)"
            )
    sheet, key = _read_csv(sheet_path, "sheet"), _read_csv(key_path, "key")
    if set(sheet) != set(key):
        raise ValueError(
            f"the sheet's rows are not the key's rows ({len(sheet)} vs {len(key)}): "
            "they come from different exports"
        )
    if original is not None:
        if manifest is not None:
            want = (manifest.get("files") or {}).get("sheet.csv")
            if want != sha256_file(original):
                raise ValueError(
                    f"{original} is not the sheet this export wrote (its sha256 differs from the "
                    "manifest's sheet.csv)"
                )
        base = _read_csv(original, "original sheet")
        if set(base) != set(sheet):
            raise ValueError("the labelled sheet's rows are not the original export's rows")
        for row_id in sorted(base):
            for field in ("question", "output_text"):
                if _norm_text(base[row_id].get(field) or "") != _norm_text(
                    sheet[row_id].get(field) or ""
                ):
                    raise ValueError(
                        f"row {row_id}: its {field} is not the original export's (rows or "
                        "columns were moved or edited in the labelled sheet)"
                    )
    if questions is not None:
        for row_id in sorted(key):
            item_id = key[row_id]["item_id"]
            if item_id not in questions:
                raise ValueError(f"row {row_id}: item {item_id!r} is not in the dataset")
            if _norm_text(questions[item_id]) != _norm_text(sheet[row_id].get("question") or ""):
                raise ValueError(
                    f"row {row_id}: the sheet's question is not item {item_id}'s: the sheet and "
                    "the key come from different exports"
                )
    strata: dict[str, dict[str, Any]] = {}
    for status in AUDIT_STATUSES:
        strata[status] = {
            "n_rows": 0,
            "n_labelled": 0,
            "n_unlabelled": 0,
            "n_no_answer": 0,
            "n_false": 0,
            "false_rows": [],
            "n_extraction_disagree": 0,
            "extraction_disagree_rows": [],
        }
    for row_id in sorted(key):
        k, status = key[row_id], key[row_id]["status"]
        if status not in strata:
            raise ValueError(f"row {row_id}: unknown status {status!r} in the key")
        st = strata[status]
        st["n_rows"] += 1
        text = sheet[row_id].get("human_answer") or ""
        if not text.strip():
            st["n_unlabelled"] += 1
            continue
        human = _human_answer(text, f"row {row_id}")
        st["n_labelled"] += 1
        st["n_no_answer"] += human is None
        gold = float(k["gold_answer"])
        right = same_number(human, gold)
        if (status == KEPT and not right) or (status != KEPT and right):
            st["n_false"] += 1
            st["false_rows"].append(row_id)
        auto = float(k["extracted_answer"]) if k["extracted_answer"].strip() else None
        if not ((human is None and auto is None) or same_number(human, auto)):
            st["n_extraction_disagree"] += 1
            st["extraction_disagree_rows"].append(row_id)
    for st in strata.values():
        n = st["n_labelled"]
        st["rate"] = st["n_false"] / n if n else None
        st["wilson_95"] = list(wilson_ci(st["n_false"], n)) if n else None
    if manifest is not None:
        drawn = {s: int(n) for s, n in (manifest.get("drawn") or {}).items()}
        rows = {s: st["n_rows"] for s, st in strata.items()}
        if drawn != rows:
            raise ValueError(f"the key's rows per stratum {rows} are not the export's {drawn}")
    kept = strata[KEPT]
    if kept["n_rows"] == 0:
        raise ValueError("the key has no kept row: the audit cannot judge false accepts")
    if any(st["n_unlabelled"] for st in strata.values()):
        verdict = "incomplete"
    elif kept["rate"] > rate:
        verdict = "block"
    else:
        verdict = "pass"
    return {
        "verdict": verdict,
        "max_false_accept_rate": rate,
        "bound": {
            "manifest": manifest is not None,
            "questions": questions is not None,
            "original": original is not None,
        },
        "false_meaning": {KEPT: "false accept", "wrong_answer": "false reject"},
        "strata": strata,
    }
