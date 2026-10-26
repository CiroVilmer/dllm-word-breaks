"""Response models of the trace API (pydantic; part of the OpenAPI document, ADR-0012)."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from dllm_planners.analysis.aggregate import PER_SAMPLE_COLUMNS, SUMMARY_COLUMNS
from dllm_planners.analysis.paired import PAIRED_COLUMNS
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow, Totals

API_VERSION = "1"


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorBody(ApiModel):
    """Body of every error the API itself raises (not FastAPI's 422 validation shape)."""

    detail: str


class Health(ApiModel):
    api_version: str
    schema_version: str
    gpu_available: bool
    loaded_model: str | None = Field(
        default=None, description="Always null in stage 1: the API loads no model (ADR-0012)."
    )


class Summary(ApiModel):
    forced_reveals: int = Field(
        description=(
            "Reveals the adapter forced (why starts with 'forced:'), counted over every forward "
            "of the decode, including positions past the first stop. Planner reasons such as "
            "forced_min are not counted."
        )
    )
    mean_chosen_conf: float | None = Field(
        description=(
            "Mean confidence of the content tokens (output tokens minus stop ids). Null when "
            "there are no content tokens."
        )
    )
    content_tokens: int = Field(
        description="Output tokens whose id is not a stop id (manifest.model.stop_ids)."
    )


class RunSummary(ApiModel):
    run_id: str
    created_at: str
    model_key: str
    revision: str
    planner_name: str
    planner_params: dict[str, Any] = Field(
        description="Parameters of the count rule (for example k, tau, steps)."
    )
    regime: dict[str, Any]
    prompt_preview: str
    group_key: str = Field(
        description="model_key@revision#prompt_sha256: same key means same prompt and weights."
    )
    sample_ids: list[str]
    totals: Totals = Field(description="Totals of the first sample.")
    git_dirty: bool | None


class GroupSummary(ApiModel):
    group_key: str
    model_key: str
    revision: str
    prompt_sha256: str
    prompt_preview: str
    runs: list[RunSummary] = Field(description="Newest first.")


class CompareRow(ApiModel):
    run_id: str
    sample_id: str
    group_key: str
    planner_name: str
    planner_params: dict[str, Any]
    regime: dict[str, Any]
    totals: Totals
    summary: Summary


class CompareResponse(ApiModel):
    runs: list[CompareRow]
    differing: list[str] = Field(
        description="Dotted config fields whose values differ between the runs."
    )


class PromptView(ApiModel):
    ids: list[int]
    pieces: list[str]
    display: list[str]
    is_special: list[bool]
    rendered: str


class SampleBundle(ApiModel):
    manifest: Manifest
    result: SampleResult = Field(
        description=(
            "Includes id_pieces and id_display, filled for traces written before those fields "
            "existed."
        )
    )
    steps: list[StepRow]
    prompt: PromptView
    summary: Summary


# --- Experiments (results/<exp>/, configs/experiments/; ADR-0013) ---------------------------

ExperimentStatus = Literal[
    "not_started", "in_progress", "complete", "invalid_spec", "orphan", "error"
]
DoneSource = Literal["runs", "report", "none"]
SummaryDoneSource = Literal["runs", "report", "mixed", "none"]

STR_COLUMNS = frozenset(
    {
        "model",
        "setting",
        "experiment",
        "run_id",
        "cell_id",
        "sample_id",
        "git_sha",
        "scorer",
        "alg",
        "dtype",
        "tag",
        "reference_setting",
        "parallel_setting",
        "reference_kind",
        "status",
        "reference_run_id",
        "parallel_run_id",
    }
)
INT_COLUMNS = frozenset({"seed", "max_new_tokens", "block_size", "identical_outputs"})
BOOL_COLUMNS = frozenset({"chat"})


def column_type(column: str) -> type:
    """Value type of a summary, paired or per-sample column (always nullable in the rows):
    counts (`n_*`, `*_n`) are ints, rates and their bounds floats."""
    if column in STR_COLUMNS:
        return str
    if column in BOOL_COLUMNS:
        return bool
    if column in INT_COLUMNS or column.startswith("n_") or column.endswith("_n"):
        return int
    return float


def _row_model(name: str, columns: tuple[str, ...], doc: str) -> type[ApiModel]:
    fields: dict[str, Any] = {c: (column_type(c) | None, ...) for c in columns}
    return create_model(name, __base__=ApiModel, __doc__=doc, **fields)


SummaryRow = _row_model(
    "SummaryRow",
    tuple(SUMMARY_COLUMNS),
    "One row of summary.csv (analysis/aggregate.py), as numbers; null where undefined.",
)
PairedRow = _row_model(
    "PairedRow",
    tuple(PAIRED_COLUMNS),
    "One row of paired.csv (analysis/paired.py), as numbers; null where undefined.",
)
PerSampleRow = _row_model(
    "PerSampleRow",
    tuple(PER_SAMPLE_COLUMNS),
    "The rates of one scored sample (aggregate.per_sample_rows); null where undefined.",
)


class ReportExperiment(ApiModel):
    name: str
    description: str | None
    spec_path: str
    spec_sha: str
    dataset_name: str
    dataset_sha: str
    n_items: int
    max_new_tokens: int
    dtype: str


class CellProvenance(ApiModel):
    run_id: str
    git_sha: str | None
    dirty: bool | None


class ReportProvenance(ApiModel):
    scorer: str
    generated_at: str
    git_sha: str | None = Field(
        description="Of the machine that ran the aggregate, not the decode."
    )
    dirty: bool | None
    cells: list[CellProvenance]


class ReportCell(ApiModel):
    """A cell as report.json recorded it when `aggregate` ran (not live)."""

    cell_id: str
    run_id: str
    model: str
    revision: str | None
    setting: str
    seed: int
    tag: str | None
    limit: int | None
    total: int
    done: int
    scored: bool
    n_scored: int


class RateDefinition(ApiModel):
    aggregation: str
    numerator: str
    denominator: str
    ci: str


class DefinitionColumns(ApiModel):
    summary: dict[str, RateDefinition]
    paired: dict[str, RateDefinition]
    per_sample: dict[str, RateDefinition]


class RateDefinitions(ApiModel):
    chart_x_axis: str
    chart_x_axis_note: str
    columns: DefinitionColumns


class Provisional(ApiModel):
    metric: str
    reviewed: bool
    notes: list[str]


class CellProgress(ApiModel):
    """A cell of the current spec (or, for an orphan, of its report) with live progress."""

    cell_id: str
    run_id: str
    model: str
    revision: str | None
    setting: str
    seed: int
    tag: str | None
    limit: int | None
    total: int = Field(description="Samples the cell should have: the dataset after its limit.")
    done: int = Field(description="Samples with a result.json; see done_source.")
    done_source: DoneSource = Field(
        description=(
            "runs: counted now in runs/<run_id>/. report: the run directory is absent (runs/ is "
            "not in git), so this is the count results/ recorded (report.json's done, else "
            "summary.csv's n_samples). none: neither exists."
        )
    )
    run_present: bool = Field(description="runs/<run_id>/ exists and belongs to this cell.")
    run_mismatch: bool = Field(
        description="runs/<run_id>/ exists but its manifest names another cell_id (done is 0)."
    )
    report_done: int | None = Field(description="done as report.json recorded it, if listed.")
    scored: bool = Field(description="Metric rows of this cell exist (report.json or summary.csv).")
    n_scored: int


class ExperimentSummary(ApiModel):
    name: str = Field(description="The spec's name (results/<name>/), or the file stem if invalid.")
    status: ExperimentStatus = Field(
        description=(
            "not_started: no sample done. in_progress / complete: done < total / done == total. "
            "invalid_spec: the spec does not load (spec_error). orphan: results/<name>/ without a "
            "spec. error: reading the experiment failed (error). Done counts follow done_source."
        )
    )
    spec_error: str | None
    description: str | None
    dataset_name: str | None
    n_items: int | None
    models: list[str]
    n_cells: int
    done: int
    total: int
    scored: int = Field(description="Scored samples over the cells (n_scored summed).")
    has_paired: bool = Field(description="paired rows with status ok exist.")
    report_available: bool
    stale: bool
    done_source: SummaryDoneSource = Field(
        description="Where the cells' done counts come from; mixed when cells differ."
    )
    error: str | None = Field(description="Why the entry could not be read (status error).")


class ExperimentReport(ApiModel):
    """report.json of an experiment plus live progress. Without a readable report.json, the rows
    come from summary.csv and paired.csv and per_sample is empty (report_available false). Every
    metric is provisional and unreviewed (see provisional)."""

    name: str
    status: ExperimentStatus
    spec_error: str | None
    report_available: bool
    report_version: int | None
    stale: bool = Field(
        description=(
            "Some check in stale_checks failed (stale_reasons): report.json's spec_sha differs "
            "from the spec's, one of its cells is not in the spec, its report_version is not "
            "supported, or a CSV is newer than it. Without report.json only the cell ids of "
            "summary.csv are checked, so false means less there."
        )
    )
    stale_reasons: list[str]
    stale_checks: list[str] = Field(
        description="The checks that ran: report_version, spec_sha, cell_ids, csv_mtime."
    )
    experiment: ReportExperiment | None = Field(
        description="From report.json, else from the current spec; null for a CSV-only orphan."
    )
    provenance: ReportProvenance | None
    cells: list[ReportCell] = Field(description="As report.json recorded them (empty without it).")
    progress: list[CellProgress] = Field(description="Live, recomputed on every request.")
    summary: list[SummaryRow]  # type: ignore[valid-type]
    paired: list[PairedRow]  # type: ignore[valid-type]
    per_sample: list[PerSampleRow]  # type: ignore[valid-type]
    definitions: RateDefinitions
    provisional: Provisional
