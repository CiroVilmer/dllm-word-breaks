"""Records produced by the batched loop (`batch_loop.decode_batch`)."""

from __future__ import annotations

from dataclasses import dataclass

from dllm_planners.decoding.records import DecodeResult


@dataclass(frozen=True)
class RowStats:
    """Forward counters of one row, recorded inside the batched loop (never by formula).

    - `batch_fwd`: every forward of the batch call (same value for every row).
    - `row_present_fwd`: forwards in which the row was in the batch tensor.
    - `row_active_fwd`: decode forwards (`full` or `partial`) in which the row had at least one
      mask inside its cap in the active sub-block and was not settled; `row_full_fwd` +
      `row_partial_fwd` split it by kind.
    - `nfe_by_role`: `prefill` (the shared prefill plus commits of blocks before the row's first
      generation block), `decode` (= `row_active_fwd`), `commit` (commits of the row's
      generation blocks while it was not finished). Inactive or inert forwards count only in
      `row_present_fwd` and `batch_fwd`.

    Dependence on the batch. `decode` and `commit` can depend on the batch: with the sub-block
    cache the refresh rule is batch-wide (`.any()`, gf:102), so another row's masks can turn a
    partial forward into a full one and change a row's tokens and its reveal schedule, which is
    what check d measures; identical counts in and out of a batch are pinned only on the CPU
    stub (the [200, 40] case). On the CPU stub, with the
    cache, a row of 40 tokens batched with another row of 40 has different tokens (and, with the
    vectorized rule, a different `decode` count) than alone [measured,
    `tests/integration/test_batch_loop_planner.py`]. `nfe_by_role["prefill"]` additionally
    depends on the batch's prompt lengths even with identical tokens: a row gets one
    prefill-role forward for every prompt-only block between the batch's `min_len // 32`
    (covered by the shared prefill) and its own first generation block, so a row of 200 tokens
    has prefill 6 in the batch [200, 40] and 1 alone [measured on the stub, same file].
    `nfe_total` (the sum of the roles) therefore changes with the batch it was decoded in. A
    comparison across batch sizes, or against batch-1 or LLaDA cells, uses (`decode` +
    `commit`) forwards per word with `prefill` reported separately (Ciro, 2026-11-07; the
    caveat above applies)."""

    batch_fwd: int
    row_present_fwd: int
    row_active_fwd: int
    row_full_fwd: int
    row_partial_fwd: int
    nfe_by_role: dict[str, int]


@dataclass(frozen=True)
class BatchDecodeResult:
    """Rows and stats in input order. `rows[i].steps` is filled only in `selection="planner"`
    mode; the vectorized threshold path leaves it empty. `wall_s` is the wall clock of the whole
    batch call (each row's `DecodeResult.wall_s` carries the same value)."""

    rows: tuple[DecodeResult, ...]
    stats: tuple[RowStats, ...]
    batch_fwd: int
    wall_s: float
    finished_rows: str
    batch_size: int
