"""Experiments service of the trace API (ADR-0013): what the benchmark viewer reads about each
experiment. Read-only over configs/experiments/ (specs), datasets/ (through the specs),
results/<exp>/ (report.json, summary.csv, paired.csv, metrics/<run_id>.jsonl) and runs/ (live
done counts, and each cell's output text for the prompt view).

Discovery is the union of the spec files and the results/*/ directories. Parsed specs, the
results listing and parsed result files are cached by file mtime and size; done counts are never
cached. A spec that does not load is an `invalid_spec` entry, never a 500; one that does not load
only because its dataset file is missing here (a gated or generated dataset) is `dataset_missing`,
and its committed report.json / CSVs are served as they are.

Staleness: a report (or, without one, summary.csv) is stale when its spec_sha differs from the
current spec file's, when one of its cells is not a cell of the current spec, when its
report_version is not supported, or when it was scored with another scorer version than the
current `SCORER` (the CSVs carry no spec_sha, so only their cell ids are checked). In every mode
a results/<exp>/finalize_failed.json (written by `bench.py run` / `report` when finalizing failed
or was refused) makes it stale, with the recorded reason: the numbers then predate that attempt.

Prompt view: one dataset item across the cells of the current spec. The text and totals are read
live from runs/<run_id>/samples/<id>/result.json (cut at the first stop token by the scorer's own
`cut_at_stop`); the words from the cell's metrics file through `MetricsIndex`. Word offsets index
into that kept text; rows scored on another kept text, cell or scorer are `stale`, not served.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from dllm_planners.analysis.aggregate import SUMMARY_COLUMNS
from dllm_planners.analysis.paired import PAIRED_COLUMNS, STATUS_OK
from dllm_planners.analysis.report import (
    FINALIZE_FAILED_NAME,
    PROVISIONAL_NOTES,
    REPORT_NAME,
    REPORT_VERSION,
    rate_definitions,
)
from dllm_planners.api.approvals import web_approval
from dllm_planners.api.errors import ApiError, Conflict, InvalidRequest, NotFound
from dllm_planners.api.models import (
    CellProgress,
    ExperimentReport,
    ExperimentStatus,
    ExperimentSummary,
    PairedRow,
    PerSampleRow,
    PromptCell,
    PromptCellTotals,
    PromptCompare,
    PromptEntry,
    PromptWord,
    Provisional,
    RateDefinitions,
    ReportCell,
    ReportExperiment,
    ReportProvenance,
    SummaryDoneSource,
    SummaryRow,
    WordsStatus,
)
from dllm_planners.api.paths import RUN_ID_PATTERN, experiment_dir_of, is_inside
from dllm_planners.bench.plan import done_ids
from dllm_planners.bench.spec import (
    Cell,
    ExperimentSpec,
    expand,
    load_spec,
    resolve_path,
    select_items,
)
from dllm_planners.data.schema import DatasetItem
from dllm_planners.ids import SAMPLE_ID_PATTERN
from dllm_planners.metrics.broken_words import SCORER, cell_tag
from dllm_planners.metrics.words import EXCLUDED, cut_at_stop
from dllm_planners.models.registry import REGISTRY_PATH, ROOT, load_registry
from dllm_planners.trace import io as trace_io

logger = logging.getLogger(__name__)

SPEC_GLOB = "*.yaml"
# What reading a spec or a result file this code did not write can raise.
UNREADABLE = (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError, csv.Error)
CSV_NAMES = ("summary.csv", "paired.csv")
# A CSV newer than report.json by more than this means they were not written by one aggregate.
# aggregate writes the CSVs just before the report, so they are expected within milliseconds
# [hypothesis: not measured here]. The 2 s margin is a guess too: that a git checkout spreads
# file mtimes by up to about that much is an unverified expectation; revisit it if the banner
# shows up on a fresh clone [hypothesis].
CSV_NEWER_TOLERANCE_NS = 2_000_000_000
REPORT_CHECKS = [
    "report_version",
    "spec_sha",
    "cell_ids",
    "csv_mtime",
    "scorer",
    "finalize_failed",
]
CSV_CHECKS = ["cell_ids", "scorer", "finalize_failed"]
NO_SPEC_CHECKS = ["scorer", "finalize_failed"]  # what runs without a loaded spec
PROMPT_PREVIEW_CHARS = 120
METRICS_DIR = "metrics"

StatKey = tuple[int, int] | None


def _stat(path: Path) -> StatKey:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


@dataclass(frozen=True)
class BenchRoots:
    runs: Path
    results: Path
    configs: Path
    datasets: Path
    registry: Path = REGISTRY_PATH  # configs/models.yaml: its revisions go into every cell_id


@dataclass(frozen=True)
class SpecEntry:
    """One spec file: loaded (spec and cells) or not (error)."""

    name: str  # the spec's name, or the file stem when it does not load
    path: Path
    spec: ExperimentSpec | None = None
    cells: tuple[Cell, ...] = ()
    error: str | None = None
    dataset_path: Path | None = None
    # The spec names a dataset file inside datasets/ that this machine lacks (a gated or
    # generated dataset that is not committed): committed results can still be shown.
    dataset_missing: bool = False
    description: str | None = None  # the YAML's description, read without the dataset


@dataclass
class ResultFiles:
    """What results/<exp>/ holds, parsed. `report` is None without a usable report.json."""

    report: dict[str, Any] | None = None
    report_version: int | None = None
    reasons: list[str] = field(default_factory=list)  # why report.json or a CSV is untrusted
    summary: list[Any] = field(default_factory=list)
    paired: list[Any] = field(default_factory=list)


def _dataset_ref(path: Path) -> Path | None:
    """The dataset path a spec names (`bench.spec.resolve_path`), without reading the dataset."""
    raw = yaml.safe_load(path.read_bytes().decode("utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("dataset"), str):
        return None  # load_spec reports the structural problem
    return resolve_path(raw["dataset"])


def _raw_description(path: Path) -> str | None:
    """The spec's `description`, read from the YAML without loading the spec."""
    try:
        raw = yaml.safe_load(path.read_bytes().decode("utf-8"))
    except UNREADABLE:
        return None
    value = raw.get("description") if isinstance(raw, dict) else None
    return value if isinstance(value, str) else None


def _spec_path(spec: ExperimentSpec) -> str:
    path = Path(spec.path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _read_manifest(run_dir: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _manifest_field(manifest: Mapping[str, Any] | None, section: str, key: str) -> Any:
    """manifest[section][key], or None when either level is missing or not a mapping."""
    part = (manifest or {}).get(section)
    return part.get(key) if isinstance(part, dict) else None


def _rows(model: type, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    """Validate rows against a row model; a column a row lacks is null."""
    return [model.model_validate({c: row.get(c) for c in columns}) for row in rows]


def _csv_rows(path: Path, model: type, columns: Sequence[str]) -> list[Any]:
    """summary.csv / paired.csv rows as typed rows: "" is null, numbers and "True"/"False" are
    coerced by the row model."""
    with path.open(encoding="utf-8", newline="") as handle:
        raw = list(csv.DictReader(handle))
    cleaned = [{k: (None if v in ("", None) else v) for k, v in row.items()} for row in raw]
    return _rows(model, columns, cleaned)


def _parse_report(data: Any) -> dict[str, Any]:
    """The typed pieces of a version-1 report. Raises ValueError, KeyError or TypeError."""
    return {
        "experiment": ReportExperiment.model_validate(data["experiment"]),
        "provenance": ReportProvenance.model_validate(data["provenance"]),
        "cells": [ReportCell.model_validate(c) for c in data["cells"]],
        "summary": _rows(SummaryRow, SUMMARY_COLUMNS, data["summary"]),
        "paired": _rows(PairedRow, PAIRED_COLUMNS, data["paired"]),
        "per_sample": [PerSampleRow.model_validate(r) for r in data["per_sample"]],
        "definitions": RateDefinitions.model_validate(data["definitions"]),
        "provisional": Provisional.model_validate(data["provisional"]),
    }


def _prompt_preview(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= PROMPT_PREVIEW_CHARS else flat[:PROMPT_PREVIEW_CHARS] + "…"


Span = tuple[int, int]
FileKey = tuple[int, int]  # (st_mtime_ns, st_size)


def _parsed_lines(data: bytes) -> list[tuple[int, int, dict[str, Any]]]:
    """(first byte, end byte, row) of every line of a JSON-lines buffer that parses to a JSON
    object. The one parsing rule of the index pass and of the served slice: a blank line, an
    unparseable line or a non-object line is skipped (logged), so a corrupt line drops that
    line only, wherever it is."""
    out: list[tuple[int, int, dict[str, Any]]] = []
    offset = 0
    for line in data.splitlines(keepends=True):
        start, offset = offset, offset + len(line)
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            logger.warning("skipping an unparseable metrics line at byte %d", start)
            continue
        if isinstance(row, dict):
            out.append((start, offset, row))
    return out


def _index_bytes(data: bytes) -> dict[str, Span]:
    """{sample_id: (first byte, end byte)} of the rows of each sample, in one linear pass. The
    scorer writes a sample's rows contiguously; if they are not, the span covers them all and
    `MetricsIndex.rows` filters the rows of other samples out."""
    spans: dict[str, Span] = {}
    for start, end, row in _parsed_lines(data):
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str):
            continue
        first = spans.get(sample_id, (start, end))[0]
        spans[sample_id] = (first, end)
    return spans


class MetricsIndex:
    """Per metrics file (results/<exp>/metrics/<run_id>.jsonl): its bytes and the byte span of
    each sample's rows, cached by (path, mtime_ns, size).

    On a miss the file is opened, fstat'ed, read whole and closed before it is indexed, so the
    cached bytes match their key even when the scorer replaces the file (write_rows renames a
    temp file over it), and the handle is held only for one read: Windows opens files without
    FILE_SHARE_DELETE, so a handle held during the index pass would make that os.replace fail. A
    hit only re-stats the path. Memory: the cache holds every metrics file read so far, whole
    (h001-smoke: six files of 1.3-2.7 MB [medido 2026-10-26]); fine for the pilot, revisit for
    much larger experiments. Thread-safe: FastAPI runs sync routes in a threadpool."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._files: dict[Path, tuple[FileKey, bytes, dict[str, Span]]] = {}

    def _load(self, path: Path) -> tuple[bytes, dict[str, Span]] | None:
        stat_key = _stat(path)
        if stat_key is None:
            return None
        with self._lock:
            hit = self._files.get(path)
        if hit is not None and hit[0] == stat_key:
            return hit[1], hit[2]
        try:
            with path.open("rb") as handle:
                stat = os.fstat(handle.fileno())
                data = handle.read()
        except OSError:
            return None
        spans = _index_bytes(data)
        with self._lock:
            self._files[path] = ((stat.st_mtime_ns, stat.st_size), data, spans)
        return data, spans

    def rows(self, path: Path, sample_id: str) -> list[dict[str, Any]] | None:
        """The rows of one sample in file order, or None without the file or the sample."""
        loaded = self._load(path)
        if loaded is None:
            return None
        data, spans = loaded
        span = spans.get(sample_id)
        if span is None:
            return None
        rows = _parsed_lines(data[span[0] : span[1]])
        return [row for _, _, row in rows if row.get("sample_id") == sample_id]


def _prompt_word(row: Mapping[str, Any]) -> PromptWord:
    return PromptWord(
        char_start=row["char_start"],
        char_end=row["char_end"],
        word=row["word"],
        oov=row.get("oov"),
        dup=row.get("dup"),
        co_revealed=row.get("co_revealed"),
        pair_co_revealed=row.get("pair_co_revealed"),
        min_conf=row.get("min_conf"),
        pieces=row.get("pieces"),
        excluded=row.get("skip") in EXCLUDED,
    )


def _words_of(
    rows: Sequence[Mapping[str, Any]] | None, cell_id: str, kept_text: str
) -> tuple[WordsStatus, list[PromptWord] | None]:
    """The scored words of one sample, or why they are not served. Rows are current only when
    they name this cell and scorer and were scored on this very kept text (so the offsets hold)."""
    rows = rows or []
    samples = [r for r in rows if r.get("kind") == "sample"]
    if not samples:
        return "unscored", None
    current = (
        len(samples) == 1
        and samples[0].get("kept_text") == kept_text
        and all(r.get("cell_id") == cell_id and r.get("scorer") == SCORER for r in rows)
    )
    if not current:
        return "stale", None
    return "scored", [_prompt_word(r) for r in rows if r.get("kind") == "word"]


def _status(done: int, total: int) -> ExperimentStatus:
    if done == 0:
        return "not_started"
    return "complete" if done >= total else "in_progress"


class ExperimentStore:
    """Discovery and reading of experiments, with the mtime caches. One per app."""

    def __init__(self, roots: BenchRoots) -> None:
        self.roots = roots
        self._lock = threading.Lock()
        self._specs: dict[Path, tuple[tuple[StatKey, StatKey, StatKey], SpecEntry]] = {}
        self._results_listing: tuple[StatKey, list[str]] | None = None
        self._files: dict[tuple[Path, str], tuple[StatKey, Any]] = {}
        self._metrics = MetricsIndex()

    # --- discovery -----------------------------------------------------------------------

    def _load_entry(self, path: Path) -> SpecEntry:
        """Cached by the stat of the spec, of its dataset and of the model registry (cell ids
        hash the dataset sha and the registry revision)."""
        spec_key, registry_key = _stat(path), _stat(self.roots.registry)
        cached = self._specs.get(path)
        if cached is not None:
            old_key, entry = cached
            dataset_key = _stat(entry.dataset_path) if entry.dataset_path else None
            if old_key == (spec_key, dataset_key, registry_key):
                return entry
        entry = self._read_entry(path)
        dataset_key = _stat(entry.dataset_path) if entry.dataset_path else None
        self._specs[path] = ((spec_key, dataset_key, registry_key), entry)
        return entry

    def _outside_datasets(self, path: Path, dataset: Path) -> SpecEntry:
        return SpecEntry(
            name=path.stem,
            path=path,
            error=f"dataset {dataset.as_posix()} is outside the datasets directory "
            f"{self.roots.datasets.as_posix()}",
            dataset_path=dataset,
        )

    def _read_entry(self, path: Path) -> SpecEntry:
        dataset: Path | None = None
        try:
            dataset = _dataset_ref(path)
            if dataset is not None and not is_inside(self.roots.datasets, dataset):
                return self._outside_datasets(path, dataset)
            spec = load_spec(path)
            if not is_inside(self.roots.datasets, spec.dataset_path):  # what load_spec read
                return self._outside_datasets(path, spec.dataset_path)
            cells = tuple(expand(spec))
        except UNREADABLE as err:
            missing = (
                isinstance(err, FileNotFoundError)
                and dataset is not None
                and is_inside(self.roots.datasets, dataset)
                and not dataset.exists()
            )
            return SpecEntry(
                name=path.stem,
                path=path,
                error=f"{type(err).__name__}: {err}",
                dataset_path=dataset,
                dataset_missing=missing,
                description=_raw_description(path) if missing else None,
            )
        return SpecEntry(
            name=spec.name, path=path, spec=spec, cells=cells, dataset_path=spec.dataset_path
        )

    def _spec_entries(self) -> dict[str, SpecEntry]:
        configs = self.roots.configs
        found: dict[str, SpecEntry] = {}
        if not configs.is_dir():
            return found
        for path in sorted(configs.glob(SPEC_GLOB)):
            if not path.is_file() or not is_inside(configs, path):
                continue
            entry = self._load_entry(path)
            if entry.name in found:
                other = found[entry.name].path.name
                if entry.error is None and path.stem not in found:
                    entry = SpecEntry(
                        name=path.stem,
                        path=path,
                        error=f"spec name {entry.name!r} is also used by {other}",
                    )
                else:
                    logger.warning("skipping spec %s: name %r taken", path.name, entry.name)
                    continue
            found[entry.name] = entry
        return found

    def _result_names(self) -> list[str]:
        results = self.roots.results
        key = _stat(results)
        if self._results_listing is not None and self._results_listing[0] == key:
            return self._results_listing[1]
        names: list[str] = []
        if results.is_dir():
            names = sorted(
                p.name
                for p in results.iterdir()
                if p.is_dir()
                and RUN_ID_PATTERN.fullmatch(p.name)
                and ".." not in p.name
                and is_inside(results, p)
            )
        self._results_listing = (key, names)
        return names

    def discover(self) -> tuple[dict[str, SpecEntry], list[str]]:
        """({name: spec entry}, orphan result names)."""
        with self._lock:
            specs = self._spec_entries()
            orphans = [name for name in self._result_names() if name not in specs]
        return specs, orphans

    # --- result files ---------------------------------------------------------------------

    def _cached(self, path: Path, kind: str, parse: Callable[[Path], Any]) -> Any:
        key = _stat(path)
        with self._lock:
            hit = self._files.get((path, kind))
        if hit is not None and hit[0] == key:
            return hit[1]
        value = parse(path)
        with self._lock:
            self._files[(path, kind)] = (key, value)
        return value

    def _read_report(self, path: Path) -> tuple[dict[str, Any] | None, int | None, list[str]]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            return None, None, [f"{REPORT_NAME} is unreadable ({type(err).__name__}: {err})"]
        version = data.get("report_version") if isinstance(data, dict) else None
        if not isinstance(version, int) or isinstance(version, bool):
            version = None
        if version != REPORT_VERSION:
            reason = (
                f"{REPORT_NAME} has report_version {version!r}; this API reads version "
                f"{REPORT_VERSION} (re-run aggregate)"
            )
            return None, version, [reason]
        try:
            return _parse_report(data), version, []
        except (ValueError, KeyError, TypeError, AttributeError) as err:
            reason = (
                f"{REPORT_NAME} does not match report_version {REPORT_VERSION} "
                f"({type(err).__name__}: {err})"
            )
            return None, version, [reason]

    def _read_csv(self, path: Path, model: type, columns: Sequence[str]) -> tuple[list, str | None]:
        try:
            return _csv_rows(path, model, columns), None
        except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as err:
            return [], f"{path.name} is unreadable ({type(err).__name__}: {err})"

    @staticmethod
    def _failed_finalize(exp_dir: Path) -> str | None:
        """Why the last finalize did not finish, from finalize_failed.json; None without it."""
        path = exp_dir / FINALIZE_FAILED_NAME
        try:
            if not path.is_file():
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            return f"{FINALIZE_FAILED_NAME} exists but is unreadable ({type(err).__name__}: {err})"
        if not isinstance(data, dict):
            return f"{FINALIZE_FAILED_NAME} exists but is not a JSON object"
        return (
            f"the last finalize did not finish (at {data.get('at')}): {data.get('reason')}; "
            "these numbers may predate the runs (fix it and re-run `bench.py report`)"
        )

    def result_files(self, exp_dir: Path) -> ResultFiles:
        files = ResultFiles()
        report_path = exp_dir / REPORT_NAME
        if report_path.is_file():
            files.report, files.report_version, reasons = self._cached(
                report_path, "report", self._read_report
            )
            files.reasons = list(reasons)  # the cached list is shared between requests
        failed = self._failed_finalize(exp_dir)
        if failed:
            files.reasons.append(failed)
        if files.report is not None:
            files.summary = files.report["summary"]
            files.paired = files.report["paired"]
            report_key = _stat(report_path)
            for name in CSV_NAMES:
                csv_key = _stat(exp_dir / name)
                if report_key and csv_key and csv_key[0] > report_key[0] + CSV_NEWER_TOLERANCE_NS:
                    files.reasons.append(
                        f"{name} is newer than {REPORT_NAME}: they come from different "
                        "aggregates (re-run aggregate)"
                    )
            return files
        for name, model, columns, target in (
            ("summary.csv", SummaryRow, SUMMARY_COLUMNS, "summary"),
            ("paired.csv", PairedRow, PAIRED_COLUMNS, "paired"),
        ):
            path = exp_dir / name
            if not path.is_file():
                continue
            rows, problem = self._cached(
                path, name, lambda p, m=model, c=columns: self._read_csv(p, m, c)
            )
            setattr(files, target, rows)
            if problem:
                files.reasons.append(problem)
        return files

    # --- progress -------------------------------------------------------------------------

    def _run_progress(
        self, run_id: str, cell_id: str
    ) -> tuple[bool, bool, set[str], dict[str, Any] | None]:
        """(run dir exists, it belongs to cell_id, done sample ids, manifest)."""
        run_dir = self.roots.runs / run_id
        if not RUN_ID_PATTERN.fullmatch(run_id) or not is_inside(self.roots.runs, run_dir):
            return False, False, set(), None
        if not run_dir.exists():
            return False, False, set(), None
        manifest = _read_manifest(run_dir)
        belongs = _manifest_field(manifest, "experiment", "cell_id") == cell_id
        return True, belongs, done_ids(run_dir) if belongs else set(), manifest

    def _progress_row(
        self,
        *,
        cell_id: str,
        run_id: str,
        model: str,
        revision: str | None,
        paradigm: str | None,
        setting: str,
        seed: int,
        tag: str | None,
        limit: int | None,
        item_ids: set[str] | None,
        total: int,
        report_cell: ReportCell | None,
        csv_scored: Mapping[str, int],
    ) -> CellProgress:
        exists, belongs, ids, manifest = self._run_progress(run_id, cell_id)
        if item_ids is not None:
            ids &= item_ids
        report_done = report_cell.done if report_cell is not None else None
        if report_cell is not None:
            scored, n_scored = report_cell.scored, report_cell.n_scored
        else:
            n_scored = csv_scored.get(cell_id, 0)
            scored = n_scored > 0
        # Without the run directory, what results/ recorded stands in: report.json's done, else
        # the scored samples of summary.csv (a scored sample was decoded).
        recorded = report_done if report_done is not None else (n_scored or None)
        if exists:
            done, source = len(ids), "runs"
        elif recorded is not None:
            done, source = recorded, "report"
        else:
            done, source = 0, "none"
        if belongs:
            manifest_revision = _manifest_field(manifest, "model", "revision")
            if isinstance(manifest_revision, str) and manifest_revision:
                revision = manifest_revision
        return CellProgress(
            cell_id=cell_id,
            run_id=run_id,
            model=model,
            revision=revision,
            paradigm=paradigm,
            setting=setting,
            seed=seed,
            tag=tag,
            limit=limit,
            total=total,
            done=done,
            done_source=source,
            run_present=belongs,
            run_mismatch=exists and not belongs,
            report_done=report_done,
            scored=scored,
            n_scored=n_scored,
        )

    def _progress(self, entry: SpecEntry | None, files: ResultFiles) -> list[CellProgress]:
        report_cells = {c.cell_id: c for c in files.report["cells"]} if files.report else {}
        csv_scored: dict[str, int] = {}
        if files.report is None:
            for row in files.summary:
                if row.cell_id is not None:
                    csv_scored[row.cell_id] = csv_scored.get(row.cell_id, 0) + (row.n_samples or 0)
        registry = load_registry(self.roots.registry)
        if entry is not None and entry.spec is not None:
            spec = entry.spec
            rows = []
            for cell in entry.cells:
                items = {i.id for i in select_items(spec.items, cell.limit)}
                rows.append(
                    self._progress_row(
                        cell_id=cell.cell_id,
                        run_id=cell.run_id,
                        model=cell.model,
                        revision=registry.get(cell.model, {}).get("revision"),
                        paradigm=paradigm_of(registry, cell.model),
                        setting=cell.slug,
                        seed=cell.seed,
                        tag=cell_tag(cell.slug),
                        limit=cell.limit,
                        item_ids=items,
                        total=len(items),
                        report_cell=report_cells.get(cell.cell_id),
                        csv_scored=csv_scored,
                    )
                )
            return rows
        # An orphan (or an invalid spec): the cells its report lists, if any.
        return [
            self._progress_row(
                cell_id=c.cell_id,
                run_id=c.run_id,
                model=c.model,
                revision=c.revision,
                paradigm=paradigm_of(registry, c.model),
                setting=c.setting,
                seed=c.seed,
                tag=c.tag,
                limit=c.limit,
                item_ids=None,
                total=c.total,
                report_cell=c,
                csv_scored=csv_scored,
            )
            for c in report_cells.values()
        ]

    # --- staleness ------------------------------------------------------------------------

    @staticmethod
    def _stale_reasons(entry: SpecEntry | None, files: ResultFiles) -> list[str]:
        reasons = list(files.reasons)
        if files.report is not None:
            found = set(files.report["provenance"].scorer.split("|"))
            source = REPORT_NAME
        else:
            found = {r.scorer for r in (*files.summary, *files.paired) if r.scorer}
            source = "summary.csv"
        if found - {SCORER}:
            reasons.append(
                f"{source} was scored with {', '.join(sorted(found))}; the current scorer is "
                f"{SCORER} (re-run score and aggregate)"
            )
        if entry is None or entry.spec is None:
            return reasons
        current = {cell.cell_id for cell in entry.cells}
        if files.report is not None:
            sha = files.report["experiment"].spec_sha
            if sha != entry.spec.spec_sha:
                reasons.append(
                    f"report spec_sha {sha[:12]} differs from the current spec's "
                    f"{entry.spec.spec_sha[:12]} ({entry.path.name} changed since the aggregate)"
                )
            listed = [c.cell_id for c in files.report["cells"]]
        else:
            listed = [row.cell_id for row in files.summary if row.cell_id is not None]
        gone = sorted(set(listed) - current)
        if gone:
            reasons.append(
                f"{source} has cells not in the current spec: {', '.join(gone)} (re-run score "
                "and aggregate)"
            )
        return reasons

    # --- public ---------------------------------------------------------------------------

    def _build(self, name: str, entry: SpecEntry | None, orphan: bool) -> ExperimentReport:
        # An invalid spec's stem need not be a valid experiment name: it then has no results.
        named = RUN_ID_PATTERN.fullmatch(name) is not None and ".." not in name
        files = (
            self.result_files(experiment_dir_of(self.roots.results, name))
            if named
            else ResultFiles()
        )
        progress = self._progress(entry, files)
        reasons = self._stale_reasons(entry, files)
        report = files.report
        if entry is not None and entry.error is not None:
            # A missing dataset is not a broken spec: the committed results still stand.
            status: ExperimentStatus = (
                "dataset_missing" if entry.dataset_missing else "invalid_spec"
            )
        elif orphan:
            status = "orphan"
        else:
            status = _status(sum(c.done for c in progress), sum(c.total for c in progress))
        experiment = report["experiment"] if report else None
        if experiment is None and entry is not None and entry.spec is not None:
            spec = entry.spec
            experiment = ReportExperiment(
                name=spec.name,
                description=spec.description,
                spec_path=_spec_path(spec),
                spec_sha=spec.spec_sha,
                dataset_name=spec.dataset_name,
                dataset_sha=spec.dataset_sha,
                n_items=len(spec.items),
                max_new_tokens=spec.max_new_tokens,
                dtype=spec.dtype,
            )
        if entry is None or entry.spec is None:
            checks: list[str] = (
                ["report_version", "csv_mtime", *NO_SPEC_CHECKS] if report else list(NO_SPEC_CHECKS)
            )
        else:
            checks = list(REPORT_CHECKS if report else CSV_CHECKS)
        return ExperimentReport(
            name=name,
            status=status,
            spec_error=entry.error if entry is not None else None,
            spec_description=entry.description if entry is not None else None,
            web_approval=web_approval(),
            report_available=report is not None,
            report_version=files.report_version,
            stale=bool(reasons),
            stale_reasons=reasons,
            stale_checks=checks,
            experiment=experiment,
            provenance=report["provenance"] if report else None,
            cells=report["cells"] if report else [],
            progress=progress,
            summary=files.summary,
            paired=files.paired,
            per_sample=report["per_sample"] if report else [],
            definitions=(
                report["definitions"]
                if report
                else RateDefinitions.model_validate(rate_definitions())
            ),
            provisional=(
                report["provisional"]
                if report
                else Provisional(metric=SCORER, reviewed=False, notes=list(PROVISIONAL_NOTES))
            ),
        )

    def report(self, name: str) -> ExperimentReport:
        experiment_dir_of(self.roots.results, name)  # 400 on a bad name
        specs, orphans = self.discover()
        if name in specs:
            return self._build(name, specs[name], orphan=False)
        if name in orphans:
            return self._build(name, None, orphan=True)
        raise NotFound(f"experiment {name!r} not found")

    # --- prompts ----------------------------------------------------------------------------

    def _loaded_entry(self, name: str) -> SpecEntry:
        """The entry of an experiment whose spec loads: its dataset is the prompt list. 404 for
        an orphan (no spec, so no dataset) or an unknown name, 409 for an invalid spec."""
        experiment_dir_of(self.roots.results, name)  # 400 on a bad name
        specs, orphans = self.discover()
        if name in specs:
            entry = specs[name]
            if entry.spec is None and entry.dataset_missing:
                raise Conflict(
                    f"experiment {name!r}: its dataset is not on this machine ({entry.error})"
                )
            if entry.spec is None:
                raise Conflict(f"experiment {name!r} has an invalid spec: {entry.error}")
            return entry
        if name in orphans:
            raise NotFound(f"experiment {name!r} has no spec, so its prompts are unknown")
        raise NotFound(f"experiment {name!r} not found")

    def _done_in_cell(self, spec: ExperimentSpec, cell: Cell) -> tuple[set[str], set[str]]:
        """(item ids the cell's limit keeps, those of them done in a run of this cell): the same
        rule as the live progress."""
        kept = {i.id for i in select_items(spec.items, cell.limit)}
        _, _, ids, _ = self._run_progress(cell.run_id, cell.cell_id)
        return kept, ids & kept

    def prompts(self, name: str) -> list[PromptEntry]:
        entry = self._loaded_entry(name)
        spec = entry.spec
        assert spec is not None  # _loaded_entry
        done = [self._done_in_cell(spec, cell)[1] for cell in entry.cells]
        return [
            PromptEntry(
                sample_id=item.id,
                preview=_prompt_preview(item.text),
                tags=list(item.tags),
                n_cells_done=sum(item.id in ids for ids in done),
            )
            for item in spec.items
        ]

    def _prompt_cell(
        self, name: str, spec: ExperimentSpec, cell: Cell, item: DatasetItem
    ) -> PromptCell:
        kept, done = self._done_in_cell(spec, cell)
        fields: dict[str, Any] = {
            "run_id": cell.run_id,
            "cell_id": cell.cell_id,
            "model": cell.model,
            "paradigm": paradigm_of(load_registry(self.roots.registry), cell.model),
            "setting": cell.slug,
            "seed": cell.seed,
            "tag": cell_tag(cell.slug),
            "included": item.id in kept,
            "done": item.id in done,
            "kept_text": None,
            "totals": None,
            "words": None,
            "words_status": "unscored",
            "error": None,
        }
        if not fields["done"]:
            return PromptCell(**fields)
        run_dir = self.roots.runs / cell.run_id  # _run_progress checked the id and containment
        sample_dir = run_dir / "samples" / item.id
        if not is_inside(run_dir, sample_dir):  # a link pointing outside the run: never read
            fields["error"] = f"sample {item.id!r} resolves outside run {cell.run_id!r}"
            return PromptCell(**fields)
        try:
            manifest = trace_io.read_manifest(run_dir)
            result = trace_io.read_result(sample_dir)
            tokens, text = cut_at_stop(result, set(manifest["model"]["stop_ids"]))
            fwds = len({int(t["reveal_fwd"]) for t in tokens})
            totals = PromptCellTotals(
                n_generated=result["totals"]["n_generated"],
                nfe_decode=result["totals"]["nfe_decode"],
                n_kept=len(tokens),
                kept_tokens_per_reveal_fwd=len(tokens) / fwds if fwds else None,
            )
        except UNREADABLE as err:  # one broken trace never hides the other cells
            fields["error"] = f"result.json is unreadable ({type(err).__name__}: {err})"
            return PromptCell(**fields)
        fields.update(kept_text=text, totals=totals)
        results = self.roots.results
        path = experiment_dir_of(results, name) / METRICS_DIR / f"{cell.run_id}.jsonl"
        if not is_inside(results, path):  # a link pointing outside results/: never read
            fields["error"] = f"{path.name} resolves outside the results directory"
            return PromptCell(**fields)
        try:
            status, words = _words_of(self._metrics.rows(path, item.id), cell.cell_id, text)
        except UNREADABLE as err:
            fields["error"] = f"{path.name} is unreadable ({type(err).__name__}: {err})"
            return PromptCell(**fields)
        fields.update(words_status=status, words=words)
        return PromptCell(**fields)

    def prompt(self, name: str, sample_id: str) -> PromptCompare:
        if not SAMPLE_ID_PATTERN.fullmatch(sample_id):
            raise InvalidRequest(f"invalid sample id {sample_id!r}")
        entry = self._loaded_entry(name)
        spec = entry.spec
        assert spec is not None  # _loaded_entry
        item = next((i for i in spec.items if i.id == sample_id), None)
        if item is None:
            raise NotFound(f"prompt {sample_id!r} is not in the dataset of experiment {name!r}")
        return PromptCompare(
            sample_id=item.id,
            text=item.text,
            tags=list(item.tags),
            cells=[self._prompt_cell(name, spec, cell, item) for cell in entry.cells],
        )

    def summaries(self) -> list[ExperimentSummary]:
        specs, orphans = self.discover()
        targets = [(n, e, False) for n, e in specs.items()] + [(n, None, True) for n in orphans]
        out = []
        for name, entry, orphan in sorted(targets, key=lambda t: t[0]):
            try:
                out.append(summarize(self._build(name, entry, orphan)))
            except (*UNREADABLE, ApiError) as err:  # one broken entry never hides the others
                logger.warning("experiment %s is unreadable: %r", name, err)
                out.append(error_summary(name, f"{type(err).__name__}: {err}"))
        return out


def paradigm_of(registry: Mapping[str, Any], model: str) -> str | None:
    """The registry's paradigm of a model key; null for a key the registry does not list."""
    paradigm = (registry.get(model) or {}).get("paradigm")
    return paradigm if isinstance(paradigm, str) else None


def summarize(report: ExperimentReport) -> ExperimentSummary:
    experiment = report.experiment
    models = list(dict.fromkeys(c.model for c in report.progress))
    if not models:
        models = list(dict.fromkeys(r.model for r in report.summary if r.model is not None))
    model_paradigms = {c.model: c.paradigm for c in reversed(report.progress)}
    model_paradigms = {m: model_paradigms.get(m) for m in models}
    if report.progress:
        scored = sum(c.n_scored for c in report.progress)
    else:
        scored = sum(r.n_samples or 0 for r in report.summary)
    return ExperimentSummary(
        name=report.name,
        status=report.status,
        spec_error=report.spec_error,
        description=experiment.description if experiment else report.spec_description,
        dataset_name=experiment.dataset_name if experiment else None,
        n_items=experiment.n_items if experiment else None,
        models=models,
        model_paradigms=model_paradigms,
        n_cells=len(report.progress),
        done=sum(c.done for c in report.progress),
        total=sum(c.total for c in report.progress),
        scored=scored,
        has_paired=any(r.status == STATUS_OK for r in report.paired),
        report_available=report.report_available,
        stale=report.stale,
        done_source=_summary_done_source(report.progress),
        error=None,
    )


def _summary_done_source(progress: Sequence[CellProgress]) -> SummaryDoneSource:
    sources = {c.done_source for c in progress}
    if not sources:
        return "none"
    if len(sources) == 1:
        return sources.pop()
    return "mixed"


def error_summary(name: str, message: str) -> ExperimentSummary:
    """The listing entry of an experiment that could not be read."""
    return ExperimentSummary(
        name=name,
        status="error",
        spec_error=None,
        description=None,
        dataset_name=None,
        n_items=None,
        models=[],
        model_paradigms={},
        n_cells=0,
        done=0,
        total=0,
        scored=0,
        has_paired=False,
        report_available=False,
        stale=False,
        done_source="none",
        error=message,
    )
