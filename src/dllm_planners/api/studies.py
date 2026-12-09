"""Studies service of the trace API: the research experiments as a whole, for the Benchmarks
overview. Read-only over results/<study>/<folder>/ (RESULT.md, HUMAN_APPROVED, DONE, tables and
plots), reports/ (PDFs) and vault/30-experiments/ (note frontmatter). Loads no model.

A study is one of the three experiments the worker ran checkpoint by checkpoint (STUDIES). Its
folders are the subdirectories of results/<study>/ (checkpoint-N first, then the auxiliary ones:
smoke, speed, token_cost, ...). Nothing here computes a statistic: the featured charts
(CHARTS) only pick columns of committed CSVs, at request time, and name the file they come from.
A chart whose file is missing or unreadable is served with `error` set and no panels, never a 500.

Review status is what the files record, nothing more: `approved` is true only when the folder
holds a HUMAN_APPROVED file (its first line is served verbatim); `not_reviewed` is the verbatim
"Not reviewed by a human" section of RESULT.md; a vault note's `declares_unreviewed` is true when
its text says "sin revisión humana".
"""

from __future__ import annotations

import csv
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import Field

from dllm_planners.api.approvals import web_approval
from dllm_planners.api.errors import InvalidRequest, NotFound
from dllm_planners.api.models import ApiModel, ErrorBody, WebApproval
from dllm_planners.api.paths import RUN_ID_PATTERN, is_inside

APPROVED_NAME = "HUMAN_APPROVED"
DONE_NAME = "DONE"
DOCUMENT_NAMES = ("RESULT.md", "report.md", "summary.md", "README.md")
NOT_REVIEWED_HEADING = "not reviewed by a human"
UNREVIEWED_PHRASE = "sin revisión humana"
CHECKPOINT_PATTERN = re.compile(r"checkpoint-(\d+)")
# Folders under a study folder that hold worker logs, raw dumps or code, not results.
SKIPPED_DIRS = frozenset({"worker-session", "jobs", "raw", "logs", "scripts", "runs", "note"})
LISTED_SUFFIXES = {
    ".csv": "table",
    ".png": "image",
    ".md": "text",
    ".txt": "text",
    ".json": "text",
}
MAX_FILES = 400
MAX_TABLE_BYTES = 5_000_000
MAX_TABLE_ROWS = 2000
MAX_TEXT_BYTES = 1_000_000
REPORT_SUFFIXES = {".pdf": "application/pdf", ".png": "image/png"}

FileKind = Literal["table", "image", "text"]
Unit = Literal["proportion", "points", "pp", "ratio", "per100", "count"]


# --- catalogue ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Study:
    id: str  # also the folder name under results/
    report_dirs: tuple[str, ...]  # under reports/
    spec_prefixes: tuple[str, ...]  # configs/experiments/ and results/ names of its cells
    vault_tags: tuple[str, ...]  # a vault note belongs to the study if it has one of these tags
    vault_exclude_tags: tuple[str, ...] = ()
    # Folders directly under results/ (no spec of their own) that belong to this study.
    extra_folders: tuple[str, ...] = ()


STUDIES: tuple[Study, ...] = (
    Study(
        id="comparison-final",
        report_dirs=("experiment_1", "checkpoint_4"),
        spec_prefixes=("cp0-", "cp1-", "cp2-", "cp3-", "cp4-"),
        # issue #27 (planner vs model) analysis scripts and their text output, before checkpoint 4
        extra_folders=("planner-vs-model",),
        vault_tags=("comparison-experiment",),
    ),
    Study(
        id="nemotron",
        report_dirs=("experiment_2_nemotron",),
        spec_prefixes=("nemo-",),
        vault_tags=("nemotron",),
        vault_exclude_tags=("fine-tuning", "engineering"),
    ),
    Study(
        id="ft-es",
        report_dirs=("experiment_3_ft_es",),
        spec_prefixes=("ft-es-",),
        vault_tags=("fine-tuning",),
    ),
)


@dataclass(frozen=True)
class Dim:
    """Where a chart dimension comes from: a column (optionally only its text after the last
    '-', e.g. cp1-main-mgsm -> mgsm), several columns joined with ' · ', or a constant."""

    columns: tuple[str, ...] = ()
    const: str | None = None
    suffix: bool = False

    def of(self, row: Mapping[str, str]) -> str:
        if self.const is not None:
            return self.const
        parts = [str(row.get(col) or "") for col in self.columns]
        if self.suffix:
            parts = [part.rsplit("-", 1)[-1] for part in parts]
        return " · ".join(parts)


@dataclass(frozen=True)
class Chart:
    """A featured chart: columns of one committed CSV, one row per bar.

    `long`: one CSV row per bar (value/lo/hi/n columns). `wide`: the ft_report side-by-side
    layout, one CSV row per metric and the models as column groups (<M>, <M>_ci_lo, <M>_ci_hi,
    <M>_n); there the panel is the metric, the row the model."""

    id: str
    study: str
    folder: str
    path: str  # relative to the folder
    layout: Literal["long", "wide"] = "long"
    panel: Dim = Dim()
    row: Dim = Dim()
    series: Dim = Dim()
    value: str = "score"
    lo: str | None = None
    hi: str | None = None
    n: str | None = None
    metric: str | None = None  # column whose text names the metric (served verbatim)
    note: str | None = None  # column served verbatim per bar (e.g. a decision label)
    filters: tuple[tuple[str, tuple[str, ...]], ...] = ()
    units: tuple[tuple[str, Unit], ...] = ()  # per panel key; "*" is the default
    wide_metrics: tuple[str, ...] = ()
    wide_models: tuple[str, ...] = ()

    def unit_of(self, panel: str) -> Unit | None:
        table = dict(self.units)
        return table.get(panel, table.get("*"))


SCORES = {"value": "score", "lo": "ci95_low", "hi": "ci95_high", "n": "n_items"}
SCORE_UNITS: tuple[tuple[str, Unit], ...] = (
    ("mgsm", "proportion"),
    ("ifeval", "proportion"),
    ("flores", "points"),
)

CHARTS: tuple[Chart, ...] = (
    Chart(
        id="exp1-k-sweep",
        study="comparison-final",
        folder="checkpoint-1",
        path="tables/main/scores.csv",
        panel=Dim(("experiment",), suffix=True),
        row=Dim(("setting",)),
        series=Dim(("lang",)),
        metric="metric",
        filters=(("model", ("fast-dllm-v2-7b",)),),
        units=SCORE_UNITS,
        **SCORES,
    ),
    Chart(
        id="exp1-table37",
        study="comparison-final",
        folder="checkpoint-1",
        path="tables/table37.csv",
        panel=Dim(const="word_break"),
        row=Dim(("scope",)),
        series=Dim(const="es − en"),
        value="estimate",
        lo="ci95_low",
        hi="ci95_high",
        n="n_pairs",
        metric="metric",
        note="label",
        units=(("*", "per100"),),
    ),
    Chart(
        id="exp1-ar-anchor",
        study="comparison-final",
        folder="checkpoint-3",
        path="tables/scores.csv",
        panel=Dim(("experiment",), suffix=True),
        row=Dim(("model", "setting")),
        series=Dim(("lang",)),
        metric="metric",
        units=SCORE_UNITS,
        **SCORES,
    ),
    Chart(
        id="exp1-l2r-pard",
        study="comparison-final",
        folder="checkpoint-4",
        path="tables/scores.csv",
        panel=Dim(("experiment",), suffix=True),
        row=Dim(("setting",)),
        series=Dim(("lang",)),
        metric="metric",
        units=SCORE_UNITS,
        **SCORES,
    ),
    Chart(
        id="nemo-languages",
        study="nemotron",
        folder="checkpoint-2",
        path="tables/report-20261129T053620Z/T1_scores.csv",
        panel=Dim(("benchmark",)),
        row=Dim(("lang",)),
        series=Dim(("decoder",)),
        value="value",
        lo="ci_lo",
        hi="ci_hi",
        n="n",
        metric="primary_scorer",
        filters=(("benchmark", ("mgsm",)), ("decoder", ("AR", "PARD t=0.9"))),
        units=(("*", "pp"),),
    ),
    Chart(
        id="nemo-decoders",
        study="nemotron",
        folder="checkpoint-1",
        path="tables/report-20261128T231418Z/T1_scores.csv",
        panel=Dim(("benchmark",)),
        row=Dim(("decoder",)),
        series=Dim(("lang",)),
        value="value",
        lo="ci_lo",
        hi="ci_hi",
        n="n",
        metric="primary_scorer",
        filters=(("lang", ("es", "en")),),
        units=(("mgsm", "pp"), ("flores", "points")),
    ),
    Chart(
        id="ftes-mgsm-es",
        study="ft-es",
        folder="checkpoint-1",
        path="tables/report-20261205T183436Z/mgsm-es_side_by_side.csv",
        layout="wide",
        series=Dim(const="es"),
        wide_metrics=("accuracy", "tpf"),
        wide_models=("M0", "M1", "M2"),
        units=(("accuracy", "proportion"), ("tpf", "ratio")),
    ),
    Chart(
        id="ftes-flores-es",
        study="ft-es",
        folder="checkpoint-2",
        path="tables/report-20261205T213740Z/flores-es_flores_rescore.csv",
        panel=Dim(const="chrf_extracted"),
        row=Dim(("cell",)),
        series=Dim(("lang",)),
        value="chrf_extracted",
        lo="chrf_extracted_ci_lo",
        hi="chrf_extracted_ci_hi",
        n="n",
        units=(("*", "points"),),
    ),
)


# --- response models ------------------------------------------------------------------------


class ChartPoint(ApiModel):
    series: str
    value: float | None
    lo: float | None
    hi: float | None
    n: int | None
    note: str | None = Field(default=None, description="Verbatim text of the chart's note column.")


class ChartRow(ApiModel):
    label: str
    points: list[ChartPoint]


class ChartPanel(ApiModel):
    key: str
    unit: Unit | None = Field(description="How the values are expressed; null when unknown.")
    metric: str | None = Field(description="The metric as the file names it, verbatim.")
    rows: list[ChartRow]


class StudyChart(ApiModel):
    """Columns of one committed CSV, unchanged (no value is computed or rounded here)."""

    id: str
    folder: str
    source: str = Field(description="The CSV, relative to the repo root (results/...).")
    panels: list[ChartPanel]
    error: str | None = Field(description="Why the file could not be read; then panels is [].")


class FolderSummary(ApiModel):
    name: str
    kind: Literal["checkpoint", "auxiliary"]
    checkpoint: int | None
    path: str = Field(description="results/<study>/<folder>")
    done: bool = Field(description="A DONE marker exists.")
    approved: bool = Field(description="A HUMAN_APPROVED file exists.")
    approval_note: str | None = Field(description="First line of HUMAN_APPROVED, verbatim.")
    document: str | None = Field(description="The folder's main document (RESULT.md, ...).")
    headline: str | None = Field(description="First paragraph of the document, verbatim.")
    not_reviewed: str | None = Field(
        description="Verbatim body of the document's 'Not reviewed by a human' section."
    )
    n_tables: int
    n_images: int
    n_texts: int = Field(description="Markdown, text and JSON files listed.")
    web_approval: WebApproval | None = Field(
        description="The recorded human approval of the results the web shows "
        "(api/approvals.yaml); "
        "independent of the HUMAN_APPROVED marker (approved)."
    )


class StudyFile(ApiModel):
    path: str = Field(description="Relative to the folder.")
    kind: FileKind
    size: int


class FolderDetail(ApiModel):
    study: str
    summary: FolderSummary
    document_text: str | None = Field(description="The whole document, verbatim (markdown).")
    files: list[StudyFile]
    files_truncated: bool


class ReportFile(ApiModel):
    path: str = Field(description="Relative to reports/.")
    title: str
    size: int


class VaultNote(ApiModel):
    path: str = Field(description="Relative to the repo root.")
    title: str
    status: str | None = Field(description="Frontmatter status (draft, active, ...).")
    created: str | None
    result: str | None = Field(description="Frontmatter `result`, verbatim (Spanish).")
    declares_unreviewed: bool = Field(description="The note says 'sin revisión humana'.")


class StudyOut(ApiModel):
    id: str
    path: str = Field(description="results/<study>")
    exists: bool
    folders: list[FolderSummary]
    charts: list[StudyChart]
    reports: list[ReportFile]
    notes: list[VaultNote]
    spec_prefixes: list[str]


class CsvTable(ApiModel):
    path: str
    columns: list[str]
    rows: list[list[str]]
    total_rows: int
    truncated: bool


class TextFile(ApiModel):
    path: str
    text: str


# --- reading --------------------------------------------------------------------------------


@dataclass(frozen=True)
class StudyRoots:
    results: Path
    reports: Path
    vault_experiments: Path
    repo: Path


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _read_text(path: Path, limit: int = MAX_TEXT_BYTES) -> str | None:
    try:
        if not path.is_file() or path.stat().st_size > limit:
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def first_paragraph(text: str) -> str | None:
    """The first block of non-blank lines that is not a heading, joined with spaces."""
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if lines:
                break
            continue
        if line.startswith("#") and not lines:
            continue
        lines.append(line)
    return " ".join(lines) or None


def section(text: str, heading: str) -> str | None:
    """The body of the first `#`-heading whose text equals `heading` (case-insensitive), up to the
    next heading of the same or a higher level."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"(#+)\s+(.*)", line.strip())
        if match and match.group(2).strip().lower() == heading:
            level = len(match.group(1))
            body: list[str] = []
            for rest in lines[index + 1 :]:
                other = re.match(r"(#+)\s", rest.strip())
                if other and len(other.group(1)) <= level:
                    break
                body.append(rest)
            return "\n".join(body).strip() or None
    return None


def _document(folder: Path) -> Path | None:
    for name in DOCUMENT_NAMES:
        if (folder / name).is_file():
            return folder / name
    return None


def _walk(folder: Path) -> tuple[list[StudyFile], bool]:
    files: list[StudyFile] = []
    truncated = False
    stack = [folder]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name not in SKIPPED_DIRS:
                    stack.append(entry)
                continue
            kind = LISTED_SUFFIXES.get(entry.suffix.lower())
            if kind is None:
                continue
            if len(files) >= MAX_FILES:
                truncated = True
                continue
            try:
                size = entry.stat().st_size
            except OSError:
                continue
            files.append(StudyFile(path=_rel(entry, folder), kind=kind, size=size))  # type: ignore[arg-type]
    files.sort(key=lambda f: (f.path.count("/"), f.path))
    return files, truncated


def _folder_summary(study_dir: Path, folder: Path, roots: StudyRoots) -> FolderSummary:
    match = CHECKPOINT_PATTERN.fullmatch(folder.name)
    approval = _read_text(folder / APPROVED_NAME)
    doc = _document(folder)
    text = _read_text(doc) if doc else None
    files, _ = _walk(folder)
    return FolderSummary(
        name=folder.name,
        kind="checkpoint" if match else "auxiliary",
        checkpoint=int(match.group(1)) if match else None,
        path=_rel(folder, roots.repo),
        done=(folder / DONE_NAME).exists(),
        approved=(folder / APPROVED_NAME).is_file(),
        approval_note=next((ln.strip() for ln in approval.splitlines() if ln.strip()), None)
        if approval
        else None,
        document=doc.name if doc else None,
        headline=first_paragraph(text) if text and doc and doc.name == "RESULT.md" else None,
        not_reviewed=section(text, NOT_REVIEWED_HEADING) if text else None,
        n_tables=sum(1 for f in files if f.kind == "table"),
        n_images=sum(1 for f in files if f.kind == "image"),
        n_texts=sum(1 for f in files if f.kind == "text"),
        web_approval=web_approval(),
    )


def _folder_order(path: Path) -> tuple[int, int, str]:
    match = CHECKPOINT_PATTERN.fullmatch(path.name)
    return (0, int(match.group(1)), path.name) if match else (1, 0, path.name)


def _float(raw: Any) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value == value else None  # NaN -> None


def _int(raw: Any) -> int | None:
    value = _float(raw)
    return int(value) if value is not None and value.is_integer() else None


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _chart_records(chart: Chart, rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    """(panel, row, series, point, metric) records in file order."""
    records: list[dict[str, Any]] = []
    if chart.layout == "wide":
        for row in rows:
            metric = row.get("metric") or ""
            if chart.wide_metrics and metric not in chart.wide_metrics:
                continue
            for model in chart.wide_models:
                if model not in row:
                    raise KeyError(f"column {model!r} missing")
                records.append(
                    {
                        "panel": metric,
                        "row": model,
                        "series": chart.series.of(row),
                        "metric": metric,
                        "point": (
                            row[model],
                            row.get(f"{model}_ci_lo"),
                            row.get(f"{model}_ci_hi"),
                            row.get(f"{model}_n"),
                            None,
                        ),
                    }
                )
        return records
    for row in rows:
        if any(row.get(col) not in allowed for col, allowed in chart.filters):
            continue
        if chart.value not in row:
            raise KeyError(f"column {chart.value!r} missing")
        records.append(
            {
                "panel": chart.panel.of(row),
                "row": chart.row.of(row),
                "series": chart.series.of(row),
                "metric": row.get(chart.metric) if chart.metric else None,
                "point": (
                    row.get(chart.value),
                    row.get(chart.lo) if chart.lo else None,
                    row.get(chart.hi) if chart.hi else None,
                    row.get(chart.n) if chart.n else None,
                    (row.get(chart.note) or None) if chart.note else None,
                ),
            }
        )
    return records


def read_chart(chart: Chart, roots: StudyRoots) -> StudyChart:
    path = roots.results / chart.study / chart.folder / chart.path
    source = _rel(path, roots.repo)
    try:
        records = _chart_records(chart, _csv(path))
    except (OSError, KeyError, ValueError, csv.Error) as exc:
        return StudyChart(
            id=chart.id, folder=chart.folder, source=source, panels=[], error=repr(exc)
        )
    panels: dict[str, ChartPanel] = {}
    row_index: dict[tuple[str, str], ChartRow] = {}
    for record in records:
        panel = panels.get(record["panel"])
        if panel is None:
            panel = ChartPanel(
                key=record["panel"],
                unit=chart.unit_of(record["panel"]),
                metric=record["metric"],
                rows=[],
            )
            panels[record["panel"]] = panel
        key = (record["panel"], record["row"])
        chart_row = row_index.get(key)
        if chart_row is None:
            chart_row = ChartRow(label=record["row"], points=[])
            row_index[key] = chart_row
            panel.rows.append(chart_row)
        value, lo, hi, n, note = record["point"]
        chart_row.points.append(
            ChartPoint(
                series=record["series"],
                value=_float(value),
                lo=_float(lo),
                hi=_float(hi),
                n=_int(n),
                note=note,
            )
        )
    return StudyChart(
        id=chart.id, folder=chart.folder, source=source, panels=list(panels.values()), error=None
    )


def _frontmatter(text: str) -> dict[str, Any]:
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    try:
        data = yaml.safe_load(text[3:end])
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


def _title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def _notes(study: Study, roots: StudyRoots) -> list[VaultNote]:
    notes: list[VaultNote] = []
    if not roots.vault_experiments.is_dir():
        return notes
    for path in sorted(roots.vault_experiments.glob("*.md")):
        text = _read_text(path)
        if text is None:
            continue
        meta = _frontmatter(text)
        tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
        tags = [str(tag) for tag in tags]
        if not any(tag in tags for tag in study.vault_tags):
            continue
        if any(tag in tags for tag in study.vault_exclude_tags):
            continue
        result = meta.get("result")
        notes.append(
            VaultNote(
                path=_rel(path, roots.repo),
                title=_title(text, path.stem),
                status=str(meta["status"]) if meta.get("status") is not None else None,
                created=str(meta["created"]) if meta.get("created") is not None else None,
                result=str(result) if result is not None else None,
                declares_unreviewed=UNREVIEWED_PHRASE in text.lower(),
            )
        )
    return notes


def _reports(study: Study, roots: StudyRoots) -> list[ReportFile]:
    found: list[ReportFile] = []
    for name in study.report_dirs:
        base = roots.reports / name
        if not base.is_dir() or not is_inside(roots.reports, base):
            continue
        for pdf in sorted(base.rglob("*.pdf")):
            if pdf.is_symlink():
                continue
            found.append(
                ReportFile(
                    path=_rel(pdf, roots.reports),
                    title=pdf.stem,
                    size=pdf.stat().st_size,
                )
            )
    return found


def _study(study_id: str) -> Study:
    for study in STUDIES:
        if study.id == study_id:
            return study
    raise NotFound(f"study {study_id!r} not found")


def _folder_dir(roots: StudyRoots, study: Study, folder: str) -> Path:
    if not RUN_ID_PATTERN.fullmatch(folder) or ".." in folder:
        raise InvalidRequest(f"invalid folder {folder!r}")
    base = roots.results if folder in study.extra_folders else roots.results / study.id
    path = base / folder
    if not path.is_dir() or path.is_symlink() or not is_inside(roots.results, path):
        raise NotFound(f"folder {folder!r} not found in study {study.id!r}")
    return path


def _file_in(base: Path, rel: str, kinds: Mapping[str, Any]) -> Path:
    """A regular file under `base`, named by a relative path without '..' and with an allowed
    suffix; never a symlink, never outside `base`."""
    parts = rel.split("/")
    if not rel or rel.startswith("/") or any(p in ("", ".", "..") for p in parts) or "\\" in rel:
        raise InvalidRequest(f"invalid path {rel!r}")
    path = base.joinpath(*parts)
    if path.suffix.lower() not in kinds:
        raise InvalidRequest(f"file type of {rel!r} is not served")
    if any(part in SKIPPED_DIRS for part in parts[:-1]):
        raise NotFound(f"file {rel!r} not found")
    if not path.is_file() or path.is_symlink() or not is_inside(base, path):
        raise NotFound(f"file {rel!r} not found")
    return path


class StudyStore:
    def __init__(self, roots: StudyRoots) -> None:
        self.roots = roots

    def study(self, study_id: str) -> StudyOut:
        study = _study(study_id)
        study_dir = self.roots.results / study.id
        folders: list[FolderSummary] = []
        if study_dir.is_dir():
            subdirs = [p for p in study_dir.iterdir() if p.is_dir() and not p.is_symlink()]
            for folder in sorted(subdirs, key=_folder_order):
                folders.append(_folder_summary(study_dir, folder, self.roots))
        for extra in study.extra_folders:
            path = self.roots.results / extra
            if path.is_dir() and not path.is_symlink():
                folders.append(_folder_summary(self.roots.results, path, self.roots))
        return StudyOut(
            id=study.id,
            path=_rel(study_dir, self.roots.repo),
            exists=study_dir.is_dir(),
            folders=folders,
            charts=[read_chart(c, self.roots) for c in CHARTS if c.study == study.id],
            reports=_reports(study, self.roots),
            notes=_notes(study, self.roots),
            spec_prefixes=list(study.spec_prefixes),
        )

    def studies(self) -> list[StudyOut]:
        return [self.study(study.id) for study in STUDIES]

    def folder(self, study_id: str, folder: str) -> FolderDetail:
        study = _study(study_id)
        path = _folder_dir(self.roots, study, folder)
        doc = _document(path)
        files, truncated = _walk(path)
        return FolderDetail(
            study=study.id,
            summary=_folder_summary(self.roots.results / study.id, path, self.roots),
            document_text=_read_text(doc) if doc else None,
            files=files,
            files_truncated=truncated,
        )

    def table(self, study_id: str, folder: str, rel: str) -> CsvTable:
        base = _folder_dir(self.roots, _study(study_id), folder)
        path = _file_in(base, rel, {".csv": True})
        if path.stat().st_size > MAX_TABLE_BYTES:
            raise InvalidRequest(f"{rel!r} is larger than {MAX_TABLE_BYTES} bytes")
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.reader(handle)
            columns = next(reader, [])
            rows = list(reader)
        return CsvTable(
            path=rel,
            columns=columns,
            rows=rows[:MAX_TABLE_ROWS],
            total_rows=len(rows),
            truncated=len(rows) > MAX_TABLE_ROWS,
        )

    def text(self, study_id: str, folder: str, rel: str) -> TextFile:
        base = _folder_dir(self.roots, _study(study_id), folder)
        path = _file_in(base, rel, {".md": True, ".txt": True, ".json": True})
        text = _read_text(path)
        if text is None:
            raise InvalidRequest(f"{rel!r} is larger than {MAX_TEXT_BYTES} bytes")
        return TextFile(path=rel, text=text)

    def image(self, study_id: str, folder: str, rel: str) -> Path:
        base = _folder_dir(self.roots, _study(study_id), folder)
        return _file_in(base, rel, {".png": True})

    def report_file(self, rel: str) -> Path:
        if not self.roots.reports.is_dir():
            raise NotFound("reports/ not found")
        return _file_in(self.roots.reports, rel, REPORT_SUFFIXES)


# --- routes ---------------------------------------------------------------------------------


def _errors(*statuses: int) -> dict[int | str, dict[str, Any]]:
    return {status: {"model": ErrorBody} for status in statuses}


def build_studies_router(roots: StudyRoots) -> APIRouter:
    router = APIRouter()
    store = StudyStore(roots)

    @router.get("/api/studies", response_model=list[StudyOut])
    def studies() -> list[StudyOut]:
        """The three research experiments, their checkpoint folders and featured charts."""
        return store.studies()

    @router.get("/api/studies/{study}", response_model=StudyOut, responses=_errors(404))
    def study(study: str) -> StudyOut:
        return store.study(study)

    @router.get(
        "/api/studies/{study}/folders/{folder}",
        response_model=FolderDetail,
        responses=_errors(400, 404),
    )
    def folder(study: str, folder: str) -> FolderDetail:
        return store.folder(study, folder)

    @router.get(
        "/api/studies/{study}/folders/{folder}/table",
        response_model=CsvTable,
        responses=_errors(400, 404),
    )
    def table(study: str, folder: str, path: str) -> CsvTable:
        """One CSV of the folder, as text cells (never reformatted)."""
        return store.table(study, folder, path)

    @router.get(
        "/api/studies/{study}/folders/{folder}/text",
        response_model=TextFile,
        responses=_errors(400, 404),
    )
    def text(study: str, folder: str, path: str) -> TextFile:
        return store.text(study, folder, path)

    @router.get(
        "/api/studies/{study}/folders/{folder}/image",
        response_class=FileResponse,
        responses={200: {"content": {"image/png": {}}}, **_errors(400, 404)},
    )
    def image(study: str, folder: str, path: str) -> FileResponse:
        return FileResponse(store.image(study, folder, path), media_type="image/png")

    @router.get(
        "/api/reports/file",
        response_class=FileResponse,
        responses={200: {"content": {"application/pdf": {}}}, **_errors(400, 404)},
    )
    def report_file(path: str) -> FileResponse:
        """A PDF or PNG under reports/."""
        resolved = store.report_file(path)
        return FileResponse(resolved, media_type=REPORT_SUFFIXES[resolved.suffix.lower()])

    return router


__all__ = [
    "CHARTS",
    "STUDIES",
    "StudyRoots",
    "StudyStore",
    "build_studies_router",
]
