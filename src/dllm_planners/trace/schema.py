"""Pydantic models of trace v0: the single source of the trace shape (ADR-0012).

Strict (`extra="forbid"`): a key the writer adds without a model change fails the drift tests.
Nullability follows what the writer emits [measured: keys and nulls read from the 5 runs under
runs/, 2026-10-21]. Fields added after trace/0 was first written are optional and append-only;
`trace/pieces.py` computes them.
"""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

# Fixed-length pairs (`win`, `char_span`) are lists of two ints: OpenAPI has no fixed-length
# tuples [sourced: Pydantic JSON Schema docs, cited in the design note].
Pair = Annotated[list[int], Field(min_length=2, max_length=2)]


class TraceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AdapterInfo(TraceModel):
    path: str = Field(description="Adapter directory as the registry gives it.")
    fingerprint: str = Field(
        description=(
            "sha256 of adapter_model.safetensors followed by the canonical JSON of "
            "adapter_config.json."
        )
    )
    scope: str = Field(description="Forwards the adapter runs in (bidirectional only).")
    step: dict[str, Any] | None = Field(
        description="Content of the adapter's step.json (training step and context), if any."
    )


class ModelInfo(TraceModel):
    key: str
    hf_id: str
    revision: str
    paradigm: str
    mask_id: int
    mask_token: str
    stop_ids: list[int]
    vocab_size: int
    adapter: AdapterInfo | None = Field(
        default=None, description="PEFT adapter on the base weights (absent without one)."
    )


class GitInfo(TraceModel):
    sha: str | None
    dirty: bool | None
    branch: str | None


class HardwareInfo(TraceModel):
    gpu: str | None
    vram_gib: float | None
    compute_capability: str | None
    driver: str | None
    gpu_exclusive: bool | None


class VersionInfo(TraceModel):
    python: str
    torch: str
    transformers: str
    cuda: str | None
    harness: str | None


class DtypeInfo(TraceModel):
    requested: str
    effective: str
    softmax_dtype: str
    attn_impl: str | None


class CountRule(TraceModel):
    rule: str
    params: dict[str, Any]


class GroupingRule(TraceModel):
    rule: str
    params: dict[str, Any]


class PlannerInfo(TraceModel):
    name: str
    count: CountRule
    grouping: GroupingRule


class SamplingInfo(TraceModel):
    temperature: float
    top_p: float | None
    seed: int = Field(
        description=(
            "Seed of the run. In a bench run it is the cell seed; each sample is decoded with its "
            "own seed derived from it and the item id, recorded in result.json (`seed`)."
        )
    )


class DatasetInfo(TraceModel):
    name: str
    split: str | None
    n: int
    prompt_ids: list[list[int]]
    sha256: str | None = Field(
        default=None,
        description="sha256 of the dataset file the prompts came from (optional; bench runs).",
    )


class PromptInfo(TraceModel):
    chat: bool
    chat_template_kwargs: dict[str, Any]
    system: str | None


class ExperimentInfo(TraceModel):
    name: str = Field(description="Experiment spec name.")
    cell_id: str = Field(
        description=(
            "Grid cell of this run: the first 12 hex chars of the sha256 of the dataset sha256, "
            "the model key and revision, the resolved run config and the seed."
        )
    )
    spec_sha: str = Field(description="sha256 of the experiment spec file.")


class OracleInfo(TraceModel):
    checked: bool
    against: str | None


class SessionInfo(TraceModel):
    started_at: str = Field(
        description="ISO time the session started (run creation for the first)."
    )
    git_sha: str | None
    dirty: bool | None
    dtype: str = Field(description="Effective dtype of the session.")
    gpu: str | None
    versions: VersionInfo


class Manifest(TraceModel):
    schema_version: str
    run_id: str
    created_at: str
    git: GitInfo
    model: ModelInfo
    dtype: DtypeInfo
    regime: dict[str, Any]
    planner: PlannerInfo
    sampling: SamplingInfo
    trace_level: int
    topk: int
    hardware: HardwareInfo
    versions: VersionInfo
    dataset: DatasetInfo
    oracle: OracleInfo
    prompt: PromptInfo | None = Field(
        default=None,
        description="How the prompt was built: chat template on or off, and its kwargs (optional; absent in older runs).",  # noqa: E501
    )
    experiment: ExperimentInfo | None = Field(
        default=None,
        description="Bench cell this run belongs to (optional; absent in CLI runs).",
    )
    sessions: list[SessionInfo] | None = Field(
        default=None,
        description=(
            "Provenance of each bench session, in order (optional; absent in CLI runs). The "
            "top-level git, dtype, hardware and versions are those of the run start, the first "
            "session; a session is appended when a resume changes git sha, dirty flag, "
            "effective dtype, GPU name, torch or transformers version and the change was "
            "allowed on purpose."
        ),
    )


class StepRow(TraceModel):
    schema_version: str
    fwd: int
    role: str = Field(description="prefill, decode or commit")
    block: int | None = Field(description="Absolute start position of the block, not an index")
    win: Pair | None
    n_masked_total: int
    n_masked_win: int
    cand: list[int]
    conf: list[float]
    entropy: list[float]
    top_ids: list[list[int]]
    top_p: list[list[float]]
    chosen: list[int]
    tok: list[int]
    why: list[str]
    chosen_conf: list[float]
    chosen_rank: list[int]
    group: int | None
    units: list[list[int]] | None
    cost: dict[str, float | int]
    score: list[float] | None = Field(
        default=None,
        description=(
            "Ranking score per candidate when it is not conf (Dream's alg confidence); "
            "chosen_rank ranks by it. Absent for the other models."
        ),
    )
    requested: int | None = Field(
        default=None,
        description=(
            "Units the count rule asked for: min(k, candidates) for top-k. Absent (null) for "
            "rules without a k and in older traces."
        ),
    )
    shortfall: int | None = Field(
        default=None,
        description=(
            "requested minus units revealed: what the grouping constraint removed. Absent "
            "(null) when requested is."
        ),
    )


class TokenRow(TraceModel):
    pos: int
    id: int
    piece: str
    reveal_fwd: int
    reveal_group: int | None
    reveal_unit: int | None = Field(default=None, description="absent in early trace/0 runs")
    conf: float
    rank: int
    forced: bool
    word_id_true: int | None
    is_word_start_true: bool
    char_span: Pair | None = Field(
        default=None,
        description="[start, end) of this token's text inside output_text (optional).",
    )


class BatchStats(TraceModel):
    """Forward counters of one row of a batched decode (`decoding/batch_loop.decode_batch`),
    recorded inside the loop. Every field is required inside the block."""

    batch_size: int = Field(description="Real number of rows of the batch call (never padded).")
    batch_index: int = Field(description="Index of the batch among the cell's batches.")
    slot: int = Field(description="Row of this sample inside its batch, in input order.")
    finished_rows: str = Field(
        description="keep (finished rows stay, inert, until the batch ends) or drop (removed)."
    )
    batch_fwd: int = Field(description="Every forward of the batch call.")
    row_present_fwd: int = Field(description="Forwards in which the row was in the batch tensor.")
    row_active_fwd: int = Field(
        description=(
            "Decode forwards (full or partial) in which the row had a mask inside its cap in the "
            "active sub-block and was not settled; equals nfe_decode. It is independent of "
            "the batch only when the row's tokens are the same; with the sub-block cache the "
            "tokens themselves can depend on the batch (the batch-wide refresh, gf:102)."
        )
    )
    row_full_fwd: int = Field(description="row_active_fwd that were full 32-token block forwards.")
    row_partial_fwd: int = Field(
        description="row_active_fwd that were partial 8-token sub-block forwards."
    )


class Totals(TraceModel):
    n_generated: int
    nfe_decode: int
    nfe_total: int
    nfe_by_role: dict[str, int]
    nfe_per_token: float
    tokens_processed_per_token: float
    t_forward_s: float
    wall_s: float
    words_out: int | None = Field(default=None, description="Words of output_text (optional).")
    batch: BatchStats | None = Field(
        default=None,
        description=(
            "Per-row stats of a batched decode (optional; absent in batch-1 samples). In a "
            "batched sample nfe_* count only the row's own forwards (nfe_by_role), reveal_fwd is "
            "the batch forward index, and wall_s = t_forward_s = the batch wall time over "
            "batch_size. nfe_decode and nfe_by_role[commit] can depend on the batch: with the "
            "sub-block cache the batch-wide refresh (gf:102) can change a row's tokens and its "
            "reveal schedule; identical counts in and out of a batch are pinned only on the CPU "
            "stub. nfe_by_role[prefill], "
            "and so nfe_total, additionally depends on the batch's prompt lengths even with "
            "identical tokens (one prefill forward per prompt-only block between the batch's "
            "shortest prompt block and the row's first generation block). Compare across batch "
            "sizes, or with batch-1 or LLaDA cells, on decode + commit forwards per word, with "
            "prefill reported separately (Ciro, 2026-11-07)."
        ),
    )


class SampleResult(TraceModel):
    schema_version: str
    sample_id: str
    prompt_ids: list[int]
    prompt_text: str
    output_ids: list[int]
    output_text: str
    stopped_by: str
    tokens: list[TokenRow]
    totals: Totals
    seed: int | None = Field(
        default=None,
        description=(
            "Seed this sample was decoded with (optional; bench runs: derived from the cell seed "
            "and the item id, see `bench.execute.sample_seed`; absent in CLI runs)."
        ),
    )
    prompt_rendered: str | None = Field(
        default=None, description="prompt_ids decoded with special tokens kept (optional)."
    )
    prompt_pieces: list[str] | None = Field(
        default=None, description="Raw piece of each prompt id (optional)."
    )
    prompt_is_special: list[bool] | None = Field(
        default=None,
        description="True when the prompt id is an added token, special or not (for example <think>) (optional).",  # noqa: E501
    )
    prompt_sha256: str | None = Field(
        default=None,
        description="sha256 of the compact JSON of prompt_ids; the prompt part of the group key (optional).",  # noqa: E501
    )
    id_pieces: dict[str, str] | None = Field(
        default=None,
        description="Raw piece of every id in the sample, keyed by str(id) (optional).",
    )
    id_display: dict[str, str] | None = Field(
        default=None,
        description="decode([id]) for every id in the sample, keyed by str(id): the text to show (optional).",  # noqa: E501
    )
