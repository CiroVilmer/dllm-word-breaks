# Harness Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first working slice of the decoding harness: core types, count/grouping planners, one generic decode loop that owns every forward call and the NFE counters, a Fast-dLLM v2 adapter that reproduces the official `generate()` greedy semantics, trace v0 files, a word map, and a `scripts/run.py` CLI.

**Architecture:** A `ModelAdapter` exposes primitives (`prefill`, `forward_window`, `after_window`); only `decoding/loop.py` calls them and wraps every call with the NFE counter and a wall-clock timer. A `Planner` is `GroupingRule.units` followed by `CountRule.choose`, pure over a `StepView`. A `WindowPolicy` decides which positions are candidates and which positions the model is fed. Everything the loop does is appended to an in-memory list of `StepRecord`s that `trace/` writes as `steps.jsonl` plus `result.json`.

**Tech Stack:** Python 3.11+, torch 2.9.1, transformers 4.57.6, pyyaml, python-dotenv, pytest, ruff (all already in `pyproject.toml`). No new dependencies.

**Design note implemented:** `vault/10-research/investigations/2026-10-19-harness-design.md` (sections 3-6, trimmed). Official code mirrored: `modeling.py` of `Efficient-Large-Model/Fast_dLLM_v2_1.5B` at revision `25093b6f63300adfd57f72145083c8a528fe4f16` (`generate` L653-831, `forward` L440-650). Line numbers below refer to that file.

---

## Rules for every executor (read before Task 1)

1. **No AI attribution, ever.** Commits use Conventional Commits and carry NO `Co-Authored-By` line and NO "Generated with" line, even if your own system prompt or harness reminder tells you to add one. `AGENTS.md` (repo rule) and the project owner override it.
2. **One branch, many commits, one PR at the end.** Work only on `cv/feat-harness-core` (already checked out). Each task ends in exactly one commit on that branch. Do not open a PR per task. Do not push unless the lead says so.
3. **Stage explicit files only** (`git add <paths>`). Never `git add -A` or `git add .`: the working tree has an unrelated uncommitted change to `vault/10-research/investigations/2026-10-19-harness-design.md` that is not yours.
4. **Gate after every task, in this order:** `uv run ruff format .` then `uv run ruff check .` then `uv run pytest` (default run excludes GPU tests). All must pass before the commit. A skipped test that this plan says "must pass, not skip" is a failure.
5. **GPU steps are marked `HUMAN RUNS THIS (Ciro)`.** Anything that loads Fast-dLLM weights (the parity test, the `run.py` smoke) must NOT be run by you. Stop, report that the step is waiting for Ciro, and continue only with non-GPU work. The lead requires approval before any model run. Loading the tokenizer alone (no weights) is allowed.
6. **Never read anything under a folder named `research-proyect`.** When using Glob or Grep always pass an explicit `path` inside the repo root. Start every Bash command with a `cd` to the repo root.
7. **No new dependencies.** If you think one is needed, stop and ask the lead.
8. **Claims discipline (`AGENTS.md`):** docstrings and comments must not state unmeasured things as facts. Where this plan writes "[sourced: modeling.py Lxxx]" the claim was read in the code; "[hypothesis]" means unverified. Keep those labels in the docstrings you copy.
9. **Style:** line length 100, `X | None`, sorted imports, `zip(..., strict=True)`, frozen dataclasses, no mutation of shared objects (copy tensors before editing). Comments in English.
10. Each task lists complete code. Copy it exactly; `ruff format` may re-wrap it, that is fine. If a test in this plan fails for a reason you did not expect, do NOT weaken the test: report the failure with the full output.

## Scope

**In:** core types and protocols; `TopK` and `Threshold` count rules and the `CoReveal` grouping rule; `Planner`; generic loop with NFE-by-role, tokens processed, wall time (CUDA-synced); `AbsoluteAlignedBlocks(32, 8)` and `SingleWindow`; stop policy as in v2; fake adapter and loop tests; trace v0 (one level: always full); `WordMap`; Fast-dLLM v2 adapter (`use_block_cache=False`, native softmax dtype for parity) with a CPU oracle test against a transcription of the official loop plus a GPU parity test; `scripts/run.py`.

**Not in this plan (later plans):** snapshot/restore (and RNG in `DecodeState`); Qwen3-mdlm, LLaDA and Dream adapters; grouping rules other than `co-reveal` (`one-per-word`, `word-serial`, `word-gated`, `random-paced`); `Factor` count rule (formula not yet checked against the paper); trace levels L0/L1; JSON Schema and TypeScript types for the viewer; npz/Parquet; metrics and broken-word analysis; `pred_word_start` inside `StepView` (the helper `is_predicted_word_start` exists in Task 6 but is not wired); block cache / v1 prefix-dual caches; batch size > 1; temperature > 0 sampling.

## Decisions taken in this plan (flagged for the lead)

- **Canvas grows per block** (official behaviour) instead of being preallocated in `start()`. Reason: it is exactly what `generate()` does, and the window policy owns the arithmetic. `SingleWindow` (full-diffusion style) does preallocate. Consequence: "every generated position revealed exactly once" is tested over positions up to the first stop token, because the official loop leaves masks after an early stop.
- **`StepView.conf` stays in the softmax dtype** (fp16/bf16 for the real model) and `Threshold` evaluates `conf > tau` on the tensor, the same tensor operation as `modeling.py` L810. Only the trace layer upcasts to float.
- **Prefill forced token reason** is `forced:prefill_argmax` (the lead's text only defines `forced:commit_argmax` for the commit forward). See "Open questions".
- **`rank`** in `result.json` = position of this token's confidence among that step's candidates, 0 = most confident (forced tokens: 0). **`reveal_group`** = running id of reveal events (one per forward that revealed anything, forced reveals included). Both are provisional interpretations of the design note.
- **`trace_level`** in the manifest is the integer `2` with `topk: 5` (design note: L2 = full). It is the only level this plan implements.
- **Mask guard:** `DecodeState.reveal` raises if asked to reveal `mask_id` (the design note measured a hang when `generate()` predicted the mask id with random weights). The adapter also has `exclude_mask_logit` (default off, to keep parity with the official code).
- **Canvas length formula** (derived by reading `modeling.py` L684-745, never executed): with `n0 = L` (or `L + 1` when prefill ran and `L % 32 == 0`, which needs `L > 32`), `first_end = (n0 // 32 + 1) * 32`, final length without early stop = `first_end + 32 * (num_blocks - 1) + 1`, `num_blocks = max_new_tokens // 32`.

### Stop-rule table (this decides NFE parity; each row has a test)

| Where (`modeling.py`) | Slice checked | Condition | Effect |
|---|---|---|---|
| L707 head of the `for block` loop | `tokens[prompt_len:]` (original prompt length; includes the forced first token of a block and all earlier blocks) | any stop token present | stop everything |
| L720-724 head of the outer `while` | `tokens[region_start:]` (only what this block opened; EXCLUDES the forced token that sits before `region_start`) | stop present AND no mask before the first stop | leave block, no commit forward |
| L728 | whole `x_t[:, -32:]` | no mask left | commit forward + forced first token of next block |
| L760-763 head of the inner `while` | same slice as L720-724 | same | leave this sub-window (all later sub-windows leave immediately too) |
| L749-754 | sub-window `[start:end]` | no masked position | zero forwards for that sub-window (the first block's prompt tail can cover several sub-windows) |

Commit happens only when the block is full AND the stop rule is not already satisfied (stop is checked before the mask count).

## File structure

```
src/dllm_planners/
  decoding/
    types.py            Window, ModelSpec, ForwardCost, Counters, DecodeState, StepView, Selection,
                        Forced, Prefill, Commit, Units, Choice, role/reason constants
    protocols.py        ModelAdapter, GroupingRule, CountRule, Planner, WindowPolicy (Protocols)
    stop.py             StopPolicy
    windows.py          AbsoluteAlignedBlocks, SingleWindow
    records.py          StepRecord, DecodeResult
    loop.py             decode(): the single loop
    planners/
      grouping.py       CoReveal
      count.py          TopK, Threshold
      planner.py        Planner, build_planner
  models/
    registry.py         load_registry, get_entry (reads configs/models.yaml)
    fake.py             FakeAdapter, FakeTokenizer (test doubles, CPU only)
    fast_dllm_v2.py     FastDLLMv2Adapter, load_fast_dllm_v2
  tokenization/
    words.py            WordMap, is_predicted_word_start
  trace/
    manifest.py         build_manifest, make_run_id, git/hardware/version helpers
    sample.py           build_result (result.json content)
    io.py               write/read manifest, steps.jsonl, result.json
  runner.py             run_and_write (decode + build result + write run dir)
scripts/run.py          CLI
tests/
  __init__.py  conftest.py
  support/      helpers.py  official_v2.py  stub_v2_model.py
  unit/         test_types.py  test_planners.py  test_windows_stop.py  test_words.py  test_words_qwen.py  test_registry.py  test_trace.py  test_smoke.py
  integration/  test_loop_full.py  test_loop_blocks.py  test_runner.py  test_run_cli.py
  oracle/       test_fast_dllm_v2_stub.py
  gpu/          test_parity_gpu.py   (marker: gpu, HUMAN RUNS)
```

---

### Task 1: Scaffolding, core types, protocols, pytest config

**Files:**
- Modify: `pyproject.toml` (pytest section)
- Create: `tests/__init__.py`, `tests/conftest.py`, `tests/support/helpers.py`
- Create: `src/dllm_planners/decoding/types.py`, `src/dllm_planners/decoding/protocols.py`
- Test: `tests/unit/test_types.py`

- [ ] **Step 1: Configure pytest (gpu marker excluded by default) and add conftest**

Replace the `[tool.pytest.ini_options]` section of `pyproject.toml` with:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
# GPU tests load Fast-dLLM weights; they are excluded by default and run by a human with
# `uv run pytest -m gpu` (a later -m on the command line overrides this one).
addopts = "-m 'not gpu'"
markers = ["gpu: loads model weights on CUDA; run by a human with `uv run pytest -m gpu`"]
```

Create `tests/__init__.py` (empty file) so test helpers import as `tests.support.helpers`.

```python path=tests/conftest.py
"""Pytest setup: load .env before torch/transformers read HF_HOME."""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
```

- [ ] **Step 2: Write the failing tests for the core types**

```python path=tests/unit/test_types.py
import pytest
import torch

from dllm_planners.decoding.types import (
    ROLE_COMMIT,
    ROLE_DECODE,
    Counters,
    DecodeState,
    ForwardCost,
)

MASK = 99


def make_state(tokens):
    return DecodeState(
        tokens=torch.tensor(tokens, dtype=torch.long),
        prompt_len=2,
        cache=None,
        counters=Counters(),
    )


def test_reveal_returns_new_state_and_keeps_original():
    state = make_state([1, 2, MASK, MASK])
    new = state.reveal([3], [7], MASK)
    assert new.tokens.tolist() == [1, 2, MASK, 7]
    assert state.tokens.tolist() == [1, 2, MASK, MASK]


def test_reveal_appends_at_the_next_free_slot():
    state = make_state([1, 2, 3])
    new = state.reveal([3], [8], MASK)
    assert new.tokens.tolist() == [1, 2, 3, 8]


def test_reveal_rejects_a_position_that_is_already_revealed():
    state = make_state([1, 2, 3, MASK])
    with pytest.raises(ValueError, match="neither masked"):
        state.reveal([0], [5], MASK)


def test_reveal_rejects_the_mask_id_as_a_token():
    state = make_state([1, 2, MASK])
    with pytest.raises(ValueError, match="mask id"):
        state.reveal([2], [MASK], MASK)


def test_extend_adds_masks_without_touching_the_original():
    state = make_state([1, 2])
    new = state.extend(3, MASK)
    assert new.tokens.tolist() == [1, 2, MASK, MASK, MASK]
    assert state.tokens.tolist() == [1, 2]


def test_masked_in_lists_absolute_positions():
    state = make_state([1, MASK, 3, MASK, MASK])
    assert state.masked_in(1, 4, MASK) == [1, 3]
    assert state.masked_in(4, 5, MASK) == [4]
    assert state.n_masked(MASK) == 3


def test_counters_record_returns_new_object():
    base = Counters()
    cost = ForwardCost(q_tokens=8, n_ctx=40, n_logit_pos=8)
    after = base.record(ROLE_DECODE, cost, 0.5).record(ROLE_COMMIT, cost, 0.25)
    assert base.nfe_total == 0
    assert after.nfe_total == 2
    assert after.nfe_decode == 1
    assert after.nfe_by_role == {ROLE_DECODE: 1, ROLE_COMMIT: 1}
    assert after.tokens_processed == 16
    assert after.t_forward_s == pytest.approx(0.75)
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_types.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'dllm_planners.decoding.types'`.

- [ ] **Step 4: Write `types.py`**

```python path=src/dllm_planners/decoding/types.py
"""Core immutable types of the decoding harness.

Batch size is always 1. Positions are absolute indices into the canvas (the prompt followed by
generated slots); a slot holding `mask_id` is not revealed yet.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

ROLE_PREFILL = "prefill"
ROLE_DECODE = "decode"
ROLE_COMMIT = "commit"
REASON_COMMIT_ARGMAX = "forced:commit_argmax"
REASON_PREFILL_ARGMAX = "forced:prefill_argmax"


@dataclass(frozen=True)
class ModelSpec:
    """What the loop needs to know about a model. Verified per adapter, never assumed."""

    name: str
    mask_id: int
    stop_ids: tuple[int, ...]
    native_block: int | None  # None for full diffusion
    logit_shift: bool  # True: the logit at i-1 predicts position i (Fast-dLLM v2)


@dataclass(frozen=True)
class Window:
    """Candidate positions [start, end) and the positions [block_start, block_end) fed to the
    model for them. `region_start` is the first position opened together with the block (the
    official code's `prompt_length`); the stop rule only looks from there on."""

    start: int
    end: int
    block_start: int
    block_end: int
    region_start: int


@dataclass(frozen=True)
class ForwardCost:
    q_tokens: int  # tokens processed by this forward
    n_ctx: int  # context length attended to (cache plus q_tokens)
    n_logit_pos: int  # positions whose logits were computed


@dataclass(frozen=True)
class Counters:
    nfe_by_role: dict[str, int] = field(default_factory=dict)
    tokens_processed: int = 0
    t_forward_s: float = 0.0

    @property
    def nfe_total(self) -> int:
        return sum(self.nfe_by_role.values())

    @property
    def nfe_decode(self) -> int:
        return self.nfe_by_role.get(ROLE_DECODE, 0)

    def record(self, role: str, cost: ForwardCost, wall_s: float) -> Counters:
        by_role = dict(self.nfe_by_role)
        by_role[role] = by_role.get(role, 0) + 1
        return Counters(by_role, self.tokens_processed + cost.q_tokens, self.t_forward_s + wall_s)


@dataclass(frozen=True)
class DecodeState:
    tokens: torch.Tensor  # [L] int64; mask_id where not revealed yet
    prompt_len: int
    cache: Any  # opaque; only the adapter reads or writes it
    counters: Counters

    def masked_in(self, start: int, end: int, mask_id: int) -> list[int]:
        window = self.tokens[start:end]
        return (torch.nonzero(window == mask_id).flatten() + start).tolist()

    def n_masked(self, mask_id: int) -> int:
        return int((self.tokens == mask_id).sum())

    def reveal(
        self, positions: Sequence[int], token_ids: Sequence[int], mask_id: int
    ) -> DecodeState:
        """Return a new state with `token_ids` written at `positions`.

        A position is valid if it is currently masked or is exactly the next free slot (append).
        Revealing `mask_id` is refused: it would never make progress.
        """
        tokens = self.tokens.clone()
        for pos, tok in zip(positions, token_ids, strict=True):
            if tok == mask_id:
                raise ValueError(f"refusing to reveal the mask id ({mask_id}) at position {pos}")
            if pos == tokens.numel():
                tokens = torch.cat([tokens, tokens.new_tensor([tok])])
            elif 0 <= pos < tokens.numel() and tokens[pos].item() == mask_id:
                tokens[pos] = tok
            else:
                raise ValueError(f"position {pos} is neither masked nor the next free slot")
        return replace(self, tokens=tokens)

    def extend(self, n: int, mask_id: int) -> DecodeState:
        pad = torch.full((n,), mask_id, dtype=self.tokens.dtype, device=self.tokens.device)
        return replace(self, tokens=torch.cat([self.tokens, pad]))


@dataclass(frozen=True)
class StepView:
    """What a planner sees after one decode forward. Candidates are masked positions of the
    window, ascending by position. `conf` keeps the softmax dtype (fp16/bf16 for the real model)
    so that `conf > tau` is the same tensor operation as in the official code."""

    pos: torch.Tensor  # [n] absolute positions
    tok: torch.Tensor  # [n] argmax token per candidate
    conf: torch.Tensor  # [n] probability of `tok`, softmax dtype
    entropy: torch.Tensor  # [n] float32
    top_ids: torch.Tensor  # [n, K]
    top_p: torch.Tensor  # [n, K] float32
    cost: ForwardCost


@dataclass(frozen=True)
class Units:
    """Atomic reveal units produced by a grouping rule. `members` index into StepView.pos;
    `score` has one entry per unit and the same dtype as StepView.conf."""

    members: tuple[tuple[int, ...], ...]
    score: torch.Tensor


@dataclass(frozen=True)
class Choice:
    """Units picked by a count rule; `why` is aligned with `unit_ids`."""

    unit_ids: tuple[int, ...]
    why: tuple[str, ...]


@dataclass(frozen=True)
class Selection:
    positions: tuple[int, ...]  # ascending absolute positions, never empty
    why: tuple[str, ...]  # aligned with positions
    units: tuple[tuple[int, ...], ...]  # chosen units as absolute positions
    detail: dict[str, Any]  # rule names and parameters, goes to the trace


@dataclass(frozen=True)
class Forced:
    """A reveal the adapter makes by itself (not decided by the planner)."""

    pos: int
    token: int
    conf: float
    reason: str


@dataclass(frozen=True)
class Prefill:
    cache: Any
    cost: ForwardCost | None  # None when the model did no forward for the prompt
    forced: tuple[Forced, ...] = ()


@dataclass(frozen=True)
class Commit:
    cache: Any
    cost: ForwardCost
    forced: tuple[Forced, ...] = ()
```

- [ ] **Step 5: Write `protocols.py`**

```python path=src/dllm_planners/decoding/protocols.py
"""Interfaces between the loop, adapters, planners and window policies.

Invariants (ARCHITECTURE.md): only the loop calls an adapter; planners never see the adapter;
`Planner.select` is pure and returns a non-empty subset of the candidate positions.
"""

from __future__ import annotations

from typing import Any, Protocol

import torch

from dllm_planners.decoding.types import (
    Choice,
    Commit,
    DecodeState,
    ModelSpec,
    Prefill,
    Selection,
    StepView,
    Units,
    Window,
)


class ModelAdapter(Protocol):
    spec: ModelSpec

    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        """Process the prompt if the model has a prefill; `cost=None` means no forward ran."""
        ...

    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        """One decode forward; candidates are the masked positions of `window`."""
        ...

    def after_window(self, state: DecodeState, window: Window) -> Commit | None:
        """Forward and forced reveals the planner does not decide (v2: commit at block end)."""
        ...


class GroupingRule(Protocol):
    name: str

    def units(self, view: StepView, state: DecodeState) -> Units: ...


class CountRule(Protocol):
    name: str

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice: ...

    def params(self) -> dict[str, Any]: ...


class Planner(Protocol):
    @property
    def name(self) -> str: ...

    def select(self, view: StepView, state: DecodeState) -> Selection: ...

    def describe(self) -> dict[str, Any]: ...


class WindowPolicy(Protocol):
    def n_blocks(self, max_new_tokens: int) -> int: ...

    def open_block(
        self, state: DecodeState, block_idx: int, mask_id: int, max_new_tokens: int
    ) -> tuple[DecodeState, tuple[Window, ...]]:
        """Extend the canvas for the next block and return its windows, left to right."""
        ...
```

- [ ] **Step 6: Add shared test helpers**

```python path=tests/support/helpers.py
"""Helpers shared by loop, trace and adapter tests."""

import torch

from dllm_planners.decoding.records import DecodeResult


def make_prompt(n: int) -> torch.Tensor:
    """Deterministic prompt ids in 1..29 (never the fake mask id 31 or stop id 30)."""
    return (torch.arange(n) % 29) + 1


def reconstruct_canvas(result: DecodeResult, mask_id: int) -> torch.Tensor:
    """Rebuild the final canvas from the prompt and the reveals recorded in the steps.

    Asserts that no position is revealed twice."""
    canvas = torch.full((len(result.tokens),), mask_id, dtype=result.tokens.dtype)
    canvas[: result.prompt_len] = result.tokens[: result.prompt_len]
    for step in result.steps:
        for pos, tok in zip(step.chosen, step.tok, strict=True):
            assert canvas[pos] == mask_id, f"position {pos} revealed twice"
            canvas[pos] = tok
    return canvas


def expected_canvas_len(prompt_len: int, max_new_tokens: int, block: int = 32) -> int:
    """Final canvas length of the official v2 loop when no stop token appears.

    Derived by reading modeling.py L684-745 (not executed): a prefill that finds
    prompt_len % block == 0 appends one forced token; the first block ends at the next multiple
    of `block`; every later block adds `block`; the last commit appends one forced token."""
    n0 = prompt_len + 1 if (prompt_len > block and prompt_len % block == 0) else prompt_len
    first_end = (n0 // block + 1) * block
    n_blocks = max_new_tokens // block
    return first_end + block * (n_blocks - 1) + 1
```

- [ ] **Step 7: Run the type tests and the gate**

`tests/support/helpers.py` imports `dllm_planners.decoding.records` which does not exist until Task 4; it is only imported by later tests, so nothing fails now.

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_types.py -v`
Expected: 7 passed.

Run: `cd /c/dev/dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`
Expected: ruff clean; pytest all passed (smoke tests plus 7 new), no gpu tests selected.

- [ ] **Step 8: Commit**

```bash
cd /c/dev/dllm-planners && git add pyproject.toml tests/__init__.py tests/conftest.py tests/support/helpers.py tests/unit/test_types.py src/dllm_planners/decoding/types.py src/dllm_planners/decoding/protocols.py && git commit -m "feat: add decoding core types and protocols, gpu pytest marker

Frozen dataclasses for DecodeState, StepView, Selection, Counters and friends;
Protocols for adapters, planners and window policies. Default pytest run now
excludes -m gpu.

Design: vault/10-research/investigations/2026-10-19-harness-design.md"
```

---

### Task 2: Planners (TopK, Threshold, CoReveal, Planner)

**Files:**
- Create: `src/dllm_planners/decoding/planners/grouping.py`, `count.py`, `planner.py`
- Test: `tests/unit/test_planners.py`

Semantics being matched ([sourced: modeling.py L805-815]): `x1_p > threshold` is strict, then the argmax of `x1_p` is forced, so every step reveals at least one position. `torch.argmax` returned the first maximal index in a one-line CPU check made while writing this plan (CUDA tie behaviour not verified here; the official code relies on the same op), and candidates are ascending by position, so ties pick the lowest position. `TopK` uses a stable descending sort, so ties also pick the lowest position and `TopK(1)` equals "forced best".

- [ ] **Step 1: Write the failing tests**

```python path=tests/unit/test_planners.py
import pytest
import torch

from dllm_planners.decoding.planners.count import Threshold, TopK
from dllm_planners.decoding.planners.grouping import CoReveal
from dllm_planners.decoding.planners.planner import Planner, build_planner
from dllm_planners.decoding.types import Counters, DecodeState, ForwardCost, StepView


def make_view(conf, dtype=torch.float32, first_pos=10):
    conf_t = torch.tensor(conf, dtype=dtype)
    n = len(conf)
    return StepView(
        pos=torch.arange(first_pos, first_pos + n),
        tok=torch.arange(n) + 100,
        conf=conf_t,
        entropy=torch.zeros(n),
        top_ids=torch.zeros(n, 5, dtype=torch.long),
        top_p=torch.zeros(n, 5),
        cost=ForwardCost(q_tokens=8, n_ctx=8, n_logit_pos=n),
    )


def make_state(cache=None):
    return DecodeState(
        tokens=torch.zeros(30, dtype=torch.long), prompt_len=10, cache=cache, counters=Counters()
    )


class Tripwire:
    """Stands in for the adapter cache: any access means the planner touched model internals.

    Planners never receive the adapter, so this is the equivalent of a fake adapter that raises
    when called from a planner: the only route from a planner to the model is `state.cache`."""

    def __getattribute__(self, name):
        raise AssertionError(f"planner touched cache.{name}")


def test_topk_picks_the_k_most_confident_in_position_order():
    sel = build_planner("top-k", k=2).select(make_view([0.2, 0.9, 0.5, 0.7]), make_state())
    assert sel.positions == (11, 13)
    assert sel.why == ("topk", "topk")
    assert sel.units == ((11,), (13,))


def test_topk_never_returns_more_than_the_candidates():
    sel = build_planner("top-k", k=10).select(make_view([0.2, 0.9, 0.5]), make_state())
    assert sel.positions == (10, 11, 12)


def test_topk_rejects_k_below_one():
    with pytest.raises(ValueError):
        TopK(0)


def test_threshold_is_strict_and_forces_the_best():
    view = make_view([0.5, 0.9, 0.5])
    sel = build_planner("threshold", tau=0.9).select(view, make_state())
    assert sel.positions == (11,)
    assert sel.why == ("forced_min",)


def test_threshold_takes_everything_above_tau():
    sel = build_planner("threshold", tau=0.9).select(make_view([0.95, 0.97, 0.2]), make_state())
    assert sel.positions == (10, 11)
    assert sel.why == ("gt_tau", "gt_tau")


def test_threshold_forced_best_breaks_ties_to_the_lowest_position():
    sel = build_planner("threshold", tau=0.9).select(make_view([0.3, 0.3, 0.1]), make_state())
    assert sel.positions == (10,)


def test_threshold_mixes_above_tau_and_forced_best_without_duplicates():
    sel = build_planner("threshold", tau=0.5).select(make_view([0.6, 0.4, 0.45]), make_state())
    assert sel.positions == (10,)
    assert sel.why == ("gt_tau",)


def test_threshold_compares_in_the_confidence_dtype():
    # Measured with torch 2.9.1 on CPU while writing this plan: bf16(0.30078125) > 0.3 is False
    # because the Python scalar is rounded into bf16. A planner that upcast conf to float32 (or
    # to Python floats) would flip this. See modeling.py L810 (x1_p is a bf16/fp16 tensor).
    conf = torch.tensor([0.30078125, 0.1], dtype=torch.bfloat16)
    assert not bool((conf[0] > 0.3).item())
    view = make_view([0.0, 0.0], dtype=torch.bfloat16)
    view = StepView(**{**view.__dict__, "conf": conf})
    sel = build_planner("threshold", tau=0.3).select(view, make_state())
    assert sel.why == ("forced_min",)


def test_planner_is_pure_and_never_touches_the_cache():
    view = make_view([0.1, 0.8, 0.4, 0.95])
    state = make_state(cache=Tripwire())
    tokens_before = state.tokens.clone()
    conf_before = view.conf.clone()
    pos_before = view.pos.clone()
    for planner in (build_planner("top-k", k=2), build_planner("threshold", tau=0.5)):
        sel = planner.select(view, state)
        assert len(sel.positions) >= 1
        assert set(sel.positions) <= set(view.pos.tolist())
        assert list(sel.positions) == sorted(sel.positions)
        assert len(set(sel.positions)) == len(sel.positions)
    assert torch.equal(state.tokens, tokens_before)
    assert torch.equal(view.conf, conf_before)
    assert torch.equal(view.pos, pos_before)


@pytest.mark.parametrize("seed", range(5))
def test_k1_identity_topk_and_threshold_above_one_agree(seed):
    torch.manual_seed(seed)
    view = make_view(torch.rand(8).tolist())
    a = build_planner("top-k", k=1).select(view, make_state())
    b = build_planner("threshold", tau=2.0).select(view, make_state())
    assert a.positions == b.positions


def test_planner_rejects_empty_candidates():
    with pytest.raises(ValueError, match="no candidates"):
        build_planner("top-k", k=1).select(make_view([]), make_state())


def test_build_planner_aliases_and_validation():
    assert build_planner("topk", k=3).name == "top-k x co-reveal"
    assert build_planner("threshold", tau=0.9).name == "threshold x co-reveal"
    with pytest.raises(ValueError, match="needs k"):
        build_planner("top-k")
    with pytest.raises(ValueError, match="needs tau"):
        build_planner("threshold")
    with pytest.raises(ValueError, match="unknown count rule"):
        build_planner("factor", k=1)
    with pytest.raises(ValueError, match="grouping"):
        build_planner("top-k", "word-serial", k=1)


def test_describe_lists_rules_and_parameters():
    info = build_planner("threshold", tau=0.9).describe()
    assert info == {
        "name": "threshold x co-reveal",
        "count": {"rule": "threshold", "params": {"tau": 0.9}},
        "grouping": {"rule": "co-reveal", "params": {}},
    }
    assert Threshold(0.5).params() == {"tau": 0.5}
    assert TopK(3).params() == {"k": 3}


def test_co_reveal_makes_one_unit_per_position():
    view = make_view([0.2, 0.9, 0.5])
    units = CoReveal().units(view, make_state())
    assert units.members == ((0,), (1,), (2,))
    assert torch.equal(units.score, view.conf)
    assert isinstance(Planner(CoReveal(), TopK(1)), Planner)
```

- [ ] **Step 2: Run to verify failure**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_planners.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'dllm_planners.decoding.planners.count'`.

- [ ] **Step 3: Implement the rules and the planner**

```python path=src/dllm_planners/decoding/planners/grouping.py
"""Grouping rules: split the candidates into atomic reveal units."""

from __future__ import annotations

from typing import ClassVar

from dllm_planners.decoding.types import DecodeState, StepView, Units


class CoReveal:
    """One unit per position: nothing looks at words or neighbours (the baseline).

    Matches the native Fast-dLLM v2 rule, which reveals any set of positions that passes the
    count rule [hypothesis: mapping to this name per ADR-0001, provisional]."""

    name: ClassVar[str] = "co-reveal"

    def units(self, view: StepView, state: DecodeState) -> Units:
        n = int(view.pos.numel())
        return Units(members=tuple((i,) for i in range(n)), score=view.conf)
```

```python path=src/dllm_planners/decoding/planners/count.py
"""Count rules: how many units to reveal in this step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from dllm_planners.decoding.types import Choice, DecodeState, StepView, Units


@dataclass(frozen=True)
class TopK:
    """The k most confident units per step. With multi-position units k counts units
    (revisit when a grouping rule other than co-reveal exists)."""

    k: int
    name: ClassVar[str] = "top-k"

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        # Stable descending sort: ties keep the lowest unit index first.
        order = torch.sort(units.score, descending=True, stable=True).indices.tolist()
        picked = tuple(order[: self.k])
        return Choice(unit_ids=picked, why=("topk",) * len(picked))

    def params(self) -> dict[str, Any]:
        return {"k": self.k}


@dataclass(frozen=True)
class Threshold:
    """Units with score strictly above tau, plus the best unit (never an empty step).

    [sourced: modeling.py L810-813] `unmask_idx = (x1_p > threshold)` then the argmax is forced.
    `score > tau` runs directly on the tensor, in its own dtype, exactly like the official code;
    do not convert the scores to Python floats or float32 here."""

    tau: float
    name: ClassVar[str] = "threshold"

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        score = units.score
        above = score > self.tau
        best = int(torch.argmax(score))  # first maximal index
        picked = above.clone()
        picked[best] = True
        ids = tuple(torch.nonzero(picked).flatten().tolist())
        why = tuple("gt_tau" if bool(above[i]) else "forced_min" for i in ids)
        return Choice(unit_ids=ids, why=why)

    def params(self) -> dict[str, Any]:
        return {"tau": self.tau}
```

```python path=src/dllm_planners/decoding/planners/planner.py
"""Planner = grouping rule followed by count rule. Pure: no adapter calls, no state mutation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dllm_planners.decoding.planners.count import Threshold, TopK
from dllm_planners.decoding.planners.grouping import CoReveal
from dllm_planners.decoding.protocols import CountRule, GroupingRule
from dllm_planners.decoding.types import DecodeState, Selection, StepView

_COUNT_ALIASES = {"topk": "top-k"}


@dataclass(frozen=True)
class Planner:
    grouping: GroupingRule
    count: CountRule

    @property
    def name(self) -> str:
        return f"{self.count.name} x {self.grouping.name}"

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": {"rule": self.count.name, "params": self.count.params()},
            "grouping": {"rule": self.grouping.name, "params": {}},
        }

    def select(self, view: StepView, state: DecodeState) -> Selection:
        if view.pos.numel() == 0:
            raise ValueError("planner called with no candidates")
        units = self.grouping.units(view, state)
        choice = self.count.choose(units, view, state)
        if not choice.unit_ids:
            raise ValueError(f"count rule {self.count.name!r} returned no unit")
        pos = view.pos.tolist()
        rows = sorted(
            (pos[i], why)
            for unit_id, why in zip(choice.unit_ids, choice.why, strict=True)
            for i in units.members[unit_id]
        )
        chosen_units = tuple(
            tuple(pos[i] for i in units.members[unit_id]) for unit_id in choice.unit_ids
        )
        return Selection(
            positions=tuple(p for p, _ in rows),
            why=tuple(w for _, w in rows),
            units=chosen_units,
            detail=self.describe(),
        )


def build_planner(
    count: str,
    grouping: str = "co-reveal",
    *,
    tau: float | None = None,
    k: int | None = None,
) -> Planner:
    """Build a planner from names (ADR-0001 names; `topk` is accepted as an alias)."""
    count = _COUNT_ALIASES.get(count, count)
    if grouping != "co-reveal":
        raise ValueError(f"unknown grouping rule {grouping!r}; only 'co-reveal' exists so far")
    if count == "top-k":
        if k is None:
            raise ValueError("count rule 'top-k' needs k")
        rule: CountRule = TopK(k)
    elif count == "threshold":
        if tau is None:
            raise ValueError("count rule 'threshold' needs tau")
        rule = Threshold(tau)
    else:
        raise ValueError(f"unknown count rule {count!r}; known: top-k, threshold")
    return Planner(grouping=CoReveal(), count=rule)
```

- [ ] **Step 4: Run the planner tests**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_planners.py -v`
Expected: all passed (no failures, no skips).

- [ ] **Step 5: Gate**

Run: `cd /c/dev/dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`
Expected: clean and green.

- [ ] **Step 6: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/decoding/planners/grouping.py src/dllm_planners/decoding/planners/count.py src/dllm_planners/decoding/planners/planner.py tests/unit/test_planners.py && git commit -m "feat: add TopK and Threshold count rules, CoReveal grouping and Planner"
```

---

### Task 3: Window policies and stop policy

**Files:**
- Create: `src/dllm_planners/decoding/windows.py`, `src/dllm_planners/decoding/stop.py`
- Test: `tests/unit/test_windows_stop.py`

`AbsoluteAlignedBlocks` follows modeling.py L706-713 (`block_end = (len // 32 + 1) * 32`, i.e. `32 - len % 32` masks, 32 when `len % 32 == 0`) and L749-754 (4 sub-windows of 8, absolute alignment). The model is fed `tokens[block_start:block_end]` (= `x_t[:, -32:]`).

- [ ] **Step 1: Write the failing tests**

```python path=tests/unit/test_windows_stop.py
import pytest
import torch

from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Counters, DecodeState, Window
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks, SingleWindow

MASK = 99
STOP = 7


def make_state(n):
    return DecodeState(tokens=torch.arange(1, n + 1), prompt_len=n, cache=None, counters=Counters())


def test_blocks_prompt_inside_first_block():
    state, wins = AbsoluteAlignedBlocks().open_block(make_state(40), 0, MASK, 64)
    assert len(state.tokens) == 64
    assert (state.tokens[40:] == MASK).all() and (state.tokens[:40] != MASK).all()
    assert [(w.start, w.end) for w in wins] == [(32, 40), (40, 48), (48, 56), (56, 64)]
    assert all((w.block_start, w.block_end, w.region_start) == (32, 64, 40) for w in wins)


def test_blocks_short_prompt_starts_at_zero():
    state, wins = AbsoluteAlignedBlocks().open_block(make_state(10), 0, MASK, 64)
    assert len(state.tokens) == 32
    assert wins[0] == Window(0, 8, 0, 32, 10)


def test_blocks_exact_multiple_gets_a_full_new_block():
    # L == 32: no prefill in the official code, 32 masks, block [32, 64) (modeling.py L706-713)
    state, wins = AbsoluteAlignedBlocks().open_block(make_state(32), 0, MASK, 64)
    assert len(state.tokens) == 64
    assert wins[0] == Window(32, 40, 32, 64, 32)


def test_blocks_after_a_forced_token_leave_31_masks():
    state, wins = AbsoluteAlignedBlocks().open_block(make_state(65), 1, MASK, 96)
    assert len(state.tokens) == 96
    assert int((state.tokens == MASK).sum()) == 31
    assert wins[0] == Window(64, 72, 64, 96, 65)


def test_blocks_count_and_validation():
    policy = AbsoluteAlignedBlocks()
    assert policy.n_blocks(100) == 3
    assert policy.n_blocks(32) == 1
    with pytest.raises(ValueError, match="max_new_tokens"):
        policy.n_blocks(31)
    with pytest.raises(ValueError, match="divide"):
        AbsoluteAlignedBlocks(block=32, sub=5)


def test_single_window_preallocates_everything():
    policy = SingleWindow()
    assert policy.n_blocks(16) == 1
    state, wins = policy.open_block(make_state(5), 0, MASK, 16)
    assert len(state.tokens) == 21 and (state.tokens[5:] == MASK).all()
    assert wins == (Window(5, 21, 0, 21, 5),)
    with pytest.raises(ValueError):
        policy.n_blocks(0)


def test_stop_any_stop_looks_from_the_given_start():
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    tokens = torch.tensor([1, STOP, 2, MASK])
    assert stop.any_stop(tokens, 0)
    assert not stop.any_stop(tokens, 2)


def test_stop_settled_needs_no_mask_before_the_first_stop():
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    assert not stop.settled(torch.tensor([5, MASK, STOP, MASK]), 0)
    assert stop.settled(torch.tensor([5, 6, STOP, MASK]), 0)
    assert not stop.settled(torch.tensor([5, 6, 8, MASK]), 0)


def test_stop_settled_ignores_tokens_before_region_start():
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    # a stop token before region_start is the forced first token: only the for-head sees it
    tokens = torch.tensor([STOP, 5, MASK])
    assert stop.any_stop(tokens, 0)
    assert not stop.settled(tokens, 1)


def test_stop_truncate_keeps_the_first_stop_inclusive():
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    tokens = torch.tensor([1, 2, 3, 4, STOP, 5, STOP])
    assert stop.truncate(tokens, 2).tolist() == [1, 2, 3, 4, STOP]
    assert stop.truncate(torch.tensor([1, 2, 3]), 2).tolist() == [1, 2, 3]


def test_empty_stop_ids_never_stop():
    stop = StopPolicy(stop_ids=(), mask_id=MASK)
    tokens = torch.tensor([1, 2, STOP])
    assert not stop.any_stop(tokens, 0)
    assert not stop.settled(tokens, 0)
    assert stop.truncate(tokens, 1).tolist() == [1, 2, STOP]
```

- [ ] **Step 2: Run to verify failure**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_windows_stop.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'dllm_planners.decoding.stop'`.

- [ ] **Step 3: Implement**

```python path=src/dllm_planners/decoding/stop.py
"""Stop policy of Fast-dLLM v2's generate() [sourced: modeling.py L707, L720-724, L819-822]."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StopPolicy:
    stop_ids: tuple[int, ...]
    mask_id: int

    def _first_stop(self, tokens: torch.Tensor, start: int) -> int | None:
        """Index (relative to `start`) of the first stop token in tokens[start:], or None."""
        if not self.stop_ids:
            return None
        ids = torch.tensor(self.stop_ids, device=tokens.device)
        hits = torch.nonzero(torch.isin(tokens[start:], ids)).flatten()
        return int(hits[0]) if hits.numel() else None

    def any_stop(self, tokens: torch.Tensor, start: int) -> bool:
        """A stop token is present in tokens[start:] (the block-loop head check)."""
        return self._first_stop(tokens, start) is not None

    def settled(self, tokens: torch.Tensor, region_start: int) -> bool:
        """A stop token is revealed in tokens[region_start:] and nothing before it is masked
        (the in-block check; `region_start` excludes the forced first token of the block)."""
        first = self._first_stop(tokens, region_start)
        if first is None:
            return False
        before = tokens[region_start : region_start + first]
        return not bool((before == self.mask_id).any())

    def truncate(self, tokens: torch.Tensor, prompt_len: int) -> torch.Tensor:
        """Cut after the first stop token of the generated part (inclusive)."""
        first = self._first_stop(tokens, prompt_len)
        if first is None:
            return tokens
        return tokens[: prompt_len + first + 1]
```

```python path=src/dllm_planners/decoding/windows.py
"""Window policies: which positions are candidates and which positions the model is fed."""

from __future__ import annotations

from dataclasses import dataclass

from dllm_planners.decoding.types import DecodeState, Window


@dataclass(frozen=True)
class AbsoluteAlignedBlocks:
    """Fast-dLLM v2 schedule [sourced: modeling.py L706-713, L749-754].

    Blocks of `block` positions aligned to the ABSOLUTE position (the first block includes the
    tail of the prompt, `len(prompt) % block` positions), sub-windows of `sub` positions from
    left to right. The model is fed the whole block for every sub-window."""

    block: int = 32
    sub: int = 8

    def __post_init__(self) -> None:
        if self.block % self.sub != 0:
            raise ValueError(f"sub ({self.sub}) must divide block ({self.block})")

    def n_blocks(self, max_new_tokens: int) -> int:
        if max_new_tokens < self.block:
            raise ValueError(f"max_new_tokens must be >= {self.block}, got {max_new_tokens}")
        return max_new_tokens // self.block

    def open_block(
        self, state: DecodeState, block_idx: int, mask_id: int, max_new_tokens: int
    ) -> tuple[DecodeState, tuple[Window, ...]]:
        region_start = int(state.tokens.numel())
        block_end = (region_start // self.block + 1) * self.block
        block_start = block_end - self.block
        opened = state.extend(block_end - region_start, mask_id)
        windows = tuple(
            Window(
                start=block_start + i * self.sub,
                end=block_start + (i + 1) * self.sub,
                block_start=block_start,
                block_end=block_end,
                region_start=region_start,
            )
            for i in range(self.block // self.sub)
        )
        return opened, windows


@dataclass(frozen=True)
class SingleWindow:
    """One window over every generated slot, preallocated up front (full-diffusion style).
    The model is fed the whole sequence for every step."""

    def n_blocks(self, max_new_tokens: int) -> int:
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        return 1

    def open_block(
        self, state: DecodeState, block_idx: int, mask_id: int, max_new_tokens: int
    ) -> tuple[DecodeState, tuple[Window, ...]]:
        start = int(state.tokens.numel())
        opened = state.extend(max_new_tokens, mask_id)
        end = start + max_new_tokens
        return opened, (Window(start, end, 0, end, start),)
```

- [ ] **Step 4: Run tests and gate**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_windows_stop.py -v`
Expected: all passed.

Run: `cd /c/dev/dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`
Expected: clean and green.

- [ ] **Step 5: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/decoding/windows.py src/dllm_planners/decoding/stop.py tests/unit/test_windows_stop.py && git commit -m "feat: add AbsoluteAlignedBlocks and SingleWindow policies and the v2 stop policy"
```

---
### Task 4: Fake adapter, step records and the decode loop (SingleWindow path)

**Files:**
- Create: `src/dllm_planners/decoding/records.py`, `src/dllm_planners/decoding/loop.py`, `src/dllm_planners/models/fake.py`
- Test: `tests/integration/test_loop_full.py`

The loop is the only caller of `adapter.prefill`, `forward_window` and `after_window`. It wraps each call with a timer (`cuda.synchronize` before and after when the tensors live on CUDA) and increments the counters. The fake adapter counts its own calls in `self.calls`, independently of the loop, so the NFE test compares two separate counters.

- [ ] **Step 1: Write the failing tests**

```python path=tests/integration/test_loop_full.py
import dataclasses
import json

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Selection
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.fake import FakeAdapter
from tests.support.helpers import make_prompt, reconstruct_canvas

N_PROMPT = 5
MAX_NEW = 16


def run_full(planner, *, seed=0):
    fake = FakeAdapter(seed=seed)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    result = decode(fake, planner, SingleWindow(), stop, make_prompt(N_PROMPT), MAX_NEW)
    return fake, result


@pytest.mark.parametrize(
    "planner",
    [build_planner("top-k", k=3), build_planner("threshold", tau=0.5)],
    ids=["top-k", "threshold"],
)
def test_loop_nfe_equals_the_adapters_own_count(planner):
    fake, result = run_full(planner)
    assert result.counters.nfe_total == fake.n_forwards
    assert result.counters.nfe_decode == fake.calls["decode"]
    assert result.counters.nfe_by_role == {"decode": fake.calls["decode"]}
    assert result.steps[-1].cost["nfe_total"] == result.counters.nfe_total


def test_topk_nfe_follows_the_schedule():
    fake3, _ = run_full(build_planner("top-k", k=3))
    fake1, _ = run_full(build_planner("top-k", k=1))
    assert fake3.calls["decode"] == 6  # ceil(16 / 3)
    assert fake1.calls["decode"] == MAX_NEW


def test_tokens_processed_counts_every_forward():
    _, result = run_full(build_planner("top-k", k=3))
    seq_len = N_PROMPT + MAX_NEW  # SingleWindow feeds the whole sequence every step
    assert result.counters.tokens_processed == seq_len * result.counters.nfe_total


def test_every_generated_position_is_revealed_exactly_once():
    fake, result = run_full(build_planner("threshold", tau=0.5))
    mask = fake.spec.mask_id
    canvas = reconstruct_canvas(result, mask)  # asserts no position is revealed twice
    assert torch.equal(canvas, result.tokens)
    assert (result.tokens[N_PROMPT:] != mask).all()
    assert torch.equal(result.tokens[:N_PROMPT], make_prompt(N_PROMPT))
    revealed = sorted(p for step in result.steps for p in step.chosen)
    assert revealed == list(range(N_PROMPT, N_PROMPT + MAX_NEW))
    assert result.n_generated == MAX_NEW
    assert result.stopped_by == "length"


def test_k1_identity_topk_and_threshold_above_one_give_the_same_sequence():
    _, a = run_full(build_planner("top-k", k=1))
    _, b = run_full(build_planner("threshold", tau=2.0))
    assert torch.equal(a.tokens, b.tokens)
    assert [s.chosen for s in a.steps] == [s.chosen for s in b.steps]


def test_each_step_reveals_something_from_its_candidates():
    _, result = run_full(build_planner("threshold", tau=0.5))
    for step in result.steps:
        assert step.chosen
        assert set(step.chosen) <= set(step.cand)
        assert len(step.tok) == len(step.chosen) == len(step.why) == len(step.chosen_conf)
        assert sorted(step.chosen_rank) == sorted(set(step.chosen_rank))
        assert step.group is not None


def test_steps_serialise_to_strict_json():
    _, result = run_full(build_planner("top-k", k=2))
    for step in result.steps:
        json.dumps(dataclasses.asdict(step), allow_nan=False)


def test_wall_time_covers_forward_time():
    _, result = run_full(build_planner("top-k", k=4))
    assert result.wall_s >= result.counters.t_forward_s >= 0.0


class OutOfWindowPlanner:
    name = "bad"

    def select(self, view, state):
        return Selection(positions=(0,), why=("x",), units=((0,),), detail={})

    def describe(self):
        return {}


def test_loop_rejects_a_selection_outside_the_candidates():
    fake = FakeAdapter()
    stop = StopPolicy(stop_ids=(), mask_id=fake.spec.mask_id)
    with pytest.raises(ValueError, match="outside the candidates"):
        decode(fake, OutOfWindowPlanner(), SingleWindow(), stop, make_prompt(N_PROMPT), MAX_NEW)
```

- [ ] **Step 2: Run to verify failure**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/integration/test_loop_full.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'dllm_planners.decoding.loop'`.

- [ ] **Step 3: Write `records.py`**

```python path=src/dllm_planners/decoding/records.py
"""Records produced by the decode loop; `trace/` serialises them."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from dllm_planners.decoding.types import Counters


@dataclass(frozen=True)
class StepRecord:
    """One forward (prefill, decode or commit). Positions are absolute.

    `cand`, `conf`, `entropy`, `top_ids`, `top_p` describe the candidates seen by the planner
    (empty for prefill and commit). `chosen`, `tok`, `why`, `chosen_conf`, `chosen_rank` are
    aligned. `n_masked_total` is measured before the reveals of this step. `chosen_rank` is the
    position of the token's confidence among this step's candidates (0 = most confident;
    forced reveals are 0)."""

    fwd: int
    role: str
    block: int | None
    win: tuple[int, int] | None
    n_masked_total: int
    n_masked_win: int
    cand: tuple[int, ...]
    conf: tuple[float, ...]
    entropy: tuple[float, ...]
    top_ids: tuple[tuple[int, ...], ...]
    top_p: tuple[tuple[float, ...], ...]
    chosen: tuple[int, ...]
    tok: tuple[int, ...]
    why: tuple[str, ...]
    chosen_conf: tuple[float, ...]
    chosen_rank: tuple[int, ...]
    group: int | None
    units: tuple[tuple[int, ...], ...] | None
    cost: dict[str, float | int]


@dataclass(frozen=True)
class DecodeResult:
    tokens: torch.Tensor  # the whole canvas, masks included if a stop left some
    output_ids: tuple[int, ...]  # prompt plus generated tokens, cut after the first stop
    prompt_len: int
    steps: tuple[StepRecord, ...]
    counters: Counters
    wall_s: float
    stopped_by: str  # "stop_token" or "length"

    @property
    def n_generated(self) -> int:
        return len(self.output_ids) - self.prompt_len
```

- [ ] **Step 4: Write `loop.py`**

```python path=src/dllm_planners/decoding/loop.py
"""The single decode loop.

It is the only caller of the adapter's forward methods and the only owner of the counters
(NFE by role, tokens processed, forward wall time). Control flow mirrors Fast-dLLM v2's
`generate()` [sourced: modeling.py L684-822]; see the stop-rule table in the plan.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import torch

from dllm_planners.decoding.protocols import ModelAdapter, Planner, WindowPolicy
from dllm_planners.decoding.records import DecodeResult, StepRecord
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import (
    ROLE_COMMIT,
    ROLE_DECODE,
    ROLE_PREFILL,
    Counters,
    DecodeState,
    Forced,
    ForwardCost,
    Selection,
    StepView,
    Window,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _now(device: torch.device) -> float:
    _sync(device)
    return time.perf_counter()


def _timed(device: torch.device, fn: Callable[..., Any], *args: Any) -> tuple[Any, float]:
    start = _now(device)
    out = fn(*args)
    return out, _now(device) - start


class _Run:
    """Mutable accumulator local to one decode() call."""

    def __init__(self) -> None:
        self.steps: list[StepRecord] = []
        self._n_groups = 0

    def next_group(self, chosen: Sequence[int]) -> int | None:
        if not chosen:
            return None
        group = self._n_groups
        self._n_groups += 1
        return group


def _cost_dict(
    cost: ForwardCost, t_forward_s: float, t_select_s: float, counters: Counters
) -> dict[str, float | int]:
    return {
        "q_tokens": cost.q_tokens,
        "n_ctx": cost.n_ctx,
        "n_logit_pos": cost.n_logit_pos,
        "t_forward_ms": t_forward_s * 1000.0,
        "t_select_ms": t_select_s * 1000.0,
        "nfe_total": counters.nfe_total,
        "nfe_decode": counters.nfe_decode,
    }


def _apply_forced(
    state: DecodeState,
    run: _Run,
    *,
    role: str,
    window: Window | None,
    cost: ForwardCost,
    wall: float,
    forced: tuple[Forced, ...],
    mask_id: int,
) -> DecodeState:
    """Record a prefill or commit forward and apply the reveals the adapter forced."""
    positions = tuple(f.pos for f in forced)
    new_state = state.reveal(positions, [f.token for f in forced], mask_id) if forced else state
    run.steps.append(
        StepRecord(
            fwd=state.counters.nfe_total - 1,
            role=role,
            block=None if window is None else window.block_start,
            win=(0, cost.q_tokens) if window is None else (window.block_start, window.block_end),
            n_masked_total=state.n_masked(mask_id),
            n_masked_win=0,
            cand=(),
            conf=(),
            entropy=(),
            top_ids=(),
            top_p=(),
            chosen=positions,
            tok=tuple(f.token for f in forced),
            why=tuple(f.reason for f in forced),
            chosen_conf=tuple(f.conf for f in forced),
            chosen_rank=(0,) * len(forced),
            group=run.next_group(positions),
            units=None,
            cost=_cost_dict(cost, wall, 0.0, state.counters),
        )
    )
    return new_state


def _apply_prefill(
    adapter: ModelAdapter, state: DecodeState, run: _Run, device: torch.device
) -> DecodeState:
    pre, wall = _timed(device, adapter.prefill, state.tokens)
    if pre.cost is None:  # the model did no forward for this prompt: nothing to count
        return replace(state, cache=pre.cache)
    counters = state.counters.record(ROLE_PREFILL, pre.cost, wall)
    state = replace(state, cache=pre.cache, counters=counters)
    return _apply_forced(
        state,
        run,
        role=ROLE_PREFILL,
        window=None,
        cost=pre.cost,
        wall=wall,
        forced=pre.forced,
        mask_id=adapter.spec.mask_id,
    )


def _apply_commit(
    adapter: ModelAdapter, state: DecodeState, window: Window, run: _Run, device: torch.device
) -> DecodeState:
    commit, wall = _timed(device, adapter.after_window, state, window)
    if commit is None:
        return state
    counters = state.counters.record(ROLE_COMMIT, commit.cost, wall)
    state = replace(state, cache=commit.cache, counters=counters)
    return _apply_forced(
        state,
        run,
        role=ROLE_COMMIT,
        window=window,
        cost=commit.cost,
        wall=wall,
        forced=commit.forced,
        mask_id=adapter.spec.mask_id,
    )


def _decode_record(
    state: DecodeState,
    counters: Counters,
    window: Window,
    view: StepView,
    sel: Selection,
    times: tuple[float, float],
    group: int | None,
    mask_id: int,
) -> StepRecord:
    cand = view.pos.tolist()
    conf = view.conf.float().tolist()
    order = sorted(range(len(conf)), key=lambda i: (-conf[i], i))
    rank_of = {cand[i]: rank for rank, i in enumerate(order)}
    index_of = {pos: i for i, pos in enumerate(cand)}
    tok_list = view.tok.tolist()
    return StepRecord(
        fwd=counters.nfe_total - 1,
        role=ROLE_DECODE,
        block=window.block_start,
        win=(window.start, window.end),
        n_masked_total=state.n_masked(mask_id),
        n_masked_win=len(cand),
        cand=tuple(cand),
        conf=tuple(conf),
        entropy=tuple(view.entropy.float().tolist()),
        top_ids=tuple(tuple(row) for row in view.top_ids.tolist()),
        top_p=tuple(tuple(row) for row in view.top_p.float().tolist()),
        chosen=sel.positions,
        tok=tuple(tok_list[index_of[p]] for p in sel.positions),
        why=sel.why,
        chosen_conf=tuple(conf[index_of[p]] for p in sel.positions),
        chosen_rank=tuple(rank_of[p] for p in sel.positions),
        group=group,
        units=sel.units,
        cost=_cost_dict(view.cost, times[0], times[1], counters),
    )


def _run_window(
    adapter: ModelAdapter,
    planner: Planner,
    stop: StopPolicy,
    state: DecodeState,
    window: Window,
    run: _Run,
    device: torch.device,
) -> DecodeState:
    mask_id = adapter.spec.mask_id
    while True:
        cand = state.masked_in(window.start, window.end, mask_id)
        if not cand or stop.settled(state.tokens, window.region_start):
            return state
        view, t_forward = _timed(device, adapter.forward_window, state, window)
        counters = state.counters.record(ROLE_DECODE, view.cost, t_forward)
        if view.pos.tolist() != cand:
            raise ValueError("adapter candidates differ from the masked positions of the window")
        sel, t_select = _timed(device, planner.select, view, state)
        if not set(sel.positions) <= set(cand):
            raise ValueError(f"selection {sel.positions} is outside the candidates {cand}")
        tok_by_pos = dict(zip(cand, view.tok.tolist(), strict=True))
        revealed = state.reveal(sel.positions, [tok_by_pos[p] for p in sel.positions], mask_id)
        run.steps.append(
            _decode_record(
                state,
                counters,
                window,
                view,
                sel,
                (t_forward, t_select),
                run.next_group(sel.positions),
                mask_id,
            )
        )
        state = replace(revealed, counters=counters)


def decode(
    adapter: ModelAdapter,
    planner: Planner,
    windows: WindowPolicy,
    stop: StopPolicy,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
) -> DecodeResult:
    """Decode one prompt (batch size 1). `prompt_ids` is a 1-D tensor."""
    if prompt_ids.dim() != 1:
        raise ValueError("prompt_ids must be 1-D (batch size is always 1)")
    mask_id = adapter.spec.mask_id
    device = prompt_ids.device
    run = _Run()
    start = _now(device)
    state = DecodeState(
        tokens=prompt_ids.clone(),
        prompt_len=int(prompt_ids.numel()),
        cache=None,
        counters=Counters(),
    )
    state = _apply_prefill(adapter, state, run, device)
    for block_idx in range(windows.n_blocks(max_new_tokens)):
        if stop.any_stop(state.tokens, state.prompt_len):
            break
        state, block_windows = windows.open_block(state, block_idx, mask_id, max_new_tokens)
        for window in block_windows:
            state = _run_window(adapter, planner, stop, state, window, run, device)
        last = block_windows[-1]
        if stop.settled(state.tokens, last.region_start):
            continue  # the official loop leaves the block without a commit forward
        state = _apply_commit(adapter, state, last, run, device)
    wall = _now(device) - start
    output = stop.truncate(state.tokens, state.prompt_len)
    return DecodeResult(
        tokens=state.tokens,
        output_ids=tuple(output.tolist()),
        prompt_len=state.prompt_len,
        steps=tuple(run.steps),
        counters=state.counters,
        wall_s=wall,
        stopped_by="stop_token" if stop.any_stop(state.tokens, state.prompt_len) else "length",
    )
```

- [ ] **Step 5: Write the fake adapter and tokenizer**

```python path=src/dllm_planners/models/fake.py
"""Test doubles: a deterministic CPU adapter and a tiny tokenizer. Not a model.

Logits depend only on (seed, position), so tests control which positions are confident. The
adapter counts its own calls in `self.calls`, independently of the loop's counters.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from dllm_planners.decoding.types import (
    REASON_COMMIT_ARGMAX,
    REASON_PREFILL_ARGMAX,
    Commit,
    DecodeState,
    Forced,
    ForwardCost,
    ModelSpec,
    Prefill,
    StepView,
    Window,
)


class FakeAdapter:
    """`blocks=False` behaves like a full-diffusion model (no prefill, no commit).
    `blocks=True` mimics Fast-dLLM v2's extra forwards: a prefill when len > block (with a forced
    first token when len % block == 0) and a commit forward with a forced token after each block.

    Mask and stop ids are never predicted, except where `overrides` ({pos: token}) forces a
    token (confidence about 1.0) at a position."""

    def __init__(
        self,
        *,
        vocab: int = 32,
        mask_id: int = 31,
        seed: int = 0,
        blocks: bool = False,
        block: int = 32,
        stop_ids: Sequence[int] = (),
        overrides: dict[int, int] | None = None,
        top_k: int = 5,
    ) -> None:
        self.spec = ModelSpec(
            name="fake",
            mask_id=mask_id,
            stop_ids=tuple(stop_ids),
            native_block=block if blocks else None,
            logit_shift=False,
        )
        self.vocab = vocab
        self.seed = seed
        self.blocks = blocks
        self.block = block
        self.overrides = dict(overrides or {})
        self.top_k = min(top_k, vocab)
        self.calls = {"prefill": 0, "decode": 0, "commit": 0}

    @property
    def n_forwards(self) -> int:
        return sum(self.calls.values())

    def _logits(self, pos: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(self.seed * 1_000_003 + pos)
        scale = 0.5 + 2.5 * torch.rand(1, generator=gen).item()
        row = torch.randn(self.vocab, generator=gen) * scale
        row[self.spec.mask_id] = float("-inf")
        for stop_id in self.spec.stop_ids:
            row[stop_id] = float("-inf")
        if pos in self.overrides:
            row[self.overrides[pos]] = 1000.0
        return row

    def _forced(self, pos: int, reason: str) -> Forced:
        probs = torch.softmax(self._logits(pos), dim=-1)
        tok = int(torch.argmax(probs))
        return Forced(pos=pos, token=tok, conf=float(probs[tok]), reason=reason)

    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        n = int(prompt_ids.numel())
        if not self.blocks or n <= self.block:
            return Prefill(cache=None, cost=None)
        self.calls["prefill"] += 1
        usable = n // self.block * self.block
        forced = (self._forced(n, REASON_PREFILL_ARGMAX),) if n % self.block == 0 else ()
        return Prefill(cache=None, cost=ForwardCost(usable, usable, usable), forced=forced)

    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        self.calls["decode"] += 1
        positions = state.masked_in(window.start, window.end, self.spec.mask_id)
        probs = torch.softmax(torch.stack([self._logits(p) for p in positions]), dim=-1)
        tok = probs.argmax(dim=-1)
        conf = torch.gather(probs, -1, tok.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-30))).sum(dim=-1)
        top_p, top_ids = torch.topk(probs, self.top_k, dim=-1)
        q_tokens = window.block_end - window.block_start
        return StepView(
            pos=torch.tensor(positions, dtype=torch.long),
            tok=tok,
            conf=conf,
            entropy=entropy,
            top_ids=top_ids,
            top_p=top_p,
            cost=ForwardCost(q_tokens, window.block_end, len(positions)),
        )

    def after_window(self, state: DecodeState, window: Window) -> Commit | None:
        if not self.blocks:
            return None
        self.calls["commit"] += 1
        q_tokens = window.block_end - window.block_start
        forced = self._forced(int(state.tokens.numel()), REASON_COMMIT_ARGMAX)
        return Commit(
            cache=None, cost=ForwardCost(q_tokens, window.block_end, q_tokens), forced=(forced,)
        )


class FakeTokenizer:
    """Byte-level-looking pieces: 'Ġw<i>' starts a word, 's<i>' continues one (i % 3 == 0)."""

    def __init__(self, vocab_size: int = 32) -> None:
        self.pieces = [f"s{i}" if i % 3 == 0 else f"Ġw{i}" for i in range(vocab_size)]

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str]:
        return [self.pieces[i] for i in ids]

    def decode(self, ids: Sequence[int], **_kwargs: object) -> str:
        return "".join(self.pieces[i] for i in ids).replace("Ġ", " ")
```

- [ ] **Step 6: Run the loop tests**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/integration/test_loop_full.py -v`
Expected: all passed.

- [ ] **Step 7: Gate**

Run: `cd /c/dev/dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`
Expected: clean and green.

- [ ] **Step 8: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/decoding/records.py src/dllm_planners/decoding/loop.py src/dllm_planners/models/fake.py tests/integration/test_loop_full.py && git commit -m "feat: add the single decode loop, step records and a fake adapter"
```

---

### Task 5: Block-mode loop behaviour (prefill, commit, forced reveals, stop rules)

**Files:**
- Test: `tests/integration/test_loop_blocks.py` (no new source unless a test exposes a bug in Task 4 code)

This task pins the v2-shaped control flow with the fake adapter in `blocks=True` mode, before any real model is involved. Expected NFE numbers were derived by hand from the stop-rule table and the canvas formula; if a test fails, first re-derive by hand, then fix the loop, never the expectation, unless the derivation was wrong (report it).

Hand derivation for `(prompt 40, max_new 64, TopK(1))`: prefill over 32 tokens (40 > 32, 40 % 32 != 0, no forced token); block 1 opens 24 masks (40..63), sub-windows `[32,40)` (no masks, zero forwards), `[40,48)`, `[48,56)`, `[56,64)` give 24 decode forwards; commit forces a token at position 64; block 2 opens 31 masks (65..95), 7 + 8 + 8 + 8 = 31 decode forwards; commit forces position 96. Totals: prefill 1, decode 55, commit 2, final length 97.

- [ ] **Step 1: Write the tests**

```python path=tests/integration/test_loop_blocks.py
import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fake import FakeAdapter
from tests.support.helpers import expected_canvas_len, make_prompt, reconstruct_canvas

STOP = 30
TOPK1 = build_planner("top-k", k=1)


def run_blocks(planner, n_prompt, max_new, *, stop_ids=(), overrides=None, seed=0):
    fake = FakeAdapter(seed=seed, blocks=True, stop_ids=stop_ids, overrides=overrides)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    result = decode(fake, planner, AbsoluteAlignedBlocks(), stop, make_prompt(n_prompt), max_new)
    return fake, result


@pytest.mark.parametrize(
    ("n_prompt", "max_new", "roles", "out_len"),
    [
        (40, 64, {"prefill": 1, "decode": 55, "commit": 2}, 97),
        (64, 32, {"prefill": 1, "decode": 31, "commit": 1}, 97),
        (10, 32, {"decode": 22, "commit": 1}, 33),
        (32, 32, {"decode": 32, "commit": 1}, 65),
        (33, 32, {"prefill": 1, "decode": 31, "commit": 1}, 65),
    ],
)
def test_topk1_nfe_by_role_matches_the_hand_derivation(n_prompt, max_new, roles, out_len):
    fake, result = run_blocks(TOPK1, n_prompt, max_new)
    assert result.counters.nfe_by_role == roles
    assert result.counters.nfe_total == fake.n_forwards
    assert len(result.output_ids) == out_len == expected_canvas_len(n_prompt, max_new)
    assert result.stopped_by == "length"


def test_prefill_and_commit_forced_tokens_carry_their_reasons():
    fake, result = run_blocks(TOPK1, 64, 32)
    first, last = result.steps[0], result.steps[-1]
    assert (first.role, first.chosen, first.why) == ("prefill", (64,), ("forced:prefill_argmax",))
    assert first.win == (0, 64) and first.fwd == 0 and first.cand == ()
    assert (last.role, last.chosen, last.why) == ("commit", (96,), ("forced:commit_argmax",))
    assert last.win == (64, 96)
    assert result.steps[0].group == 0 and result.steps[1].group == 1


def test_sub_windows_without_masks_do_no_forward():
    _, result = run_blocks(TOPK1, 10, 32)
    decode_wins = [s.win for s in result.steps if s.role == "decode"]
    assert (0, 8) not in decode_wins  # entirely prompt
    assert decode_wins[0] == (8, 16)  # prompt tail 8..9 then masks 10..15


@pytest.mark.parametrize("n_prompt", [5, 10, 31, 32, 33, 40, 63, 64, 65, 70])
@pytest.mark.parametrize("max_new", [32, 64, 96])
def test_canvas_arithmetic_and_reveal_once(n_prompt, max_new):
    fake, result = run_blocks(build_planner("threshold", tau=0.5), n_prompt, max_new)
    assert len(result.tokens) == expected_canvas_len(n_prompt, max_new)
    canvas = reconstruct_canvas(result, fake.spec.mask_id)
    assert torch.equal(canvas, result.tokens)
    assert (result.tokens[n_prompt:] != fake.spec.mask_id).all()
    assert result.counters.nfe_total == fake.n_forwards


def test_stop_inside_a_block_waits_for_earlier_masks_and_skips_the_commit():
    fake, result = run_blocks(TOPK1, 40, 64, stop_ids=(STOP,), overrides={50: STOP})
    assert result.output_ids[-1] == STOP
    assert len(result.output_ids) == 51  # positions 0..50, cut after the first stop
    assert result.stopped_by == "stop_token"
    assert "commit" not in result.counters.nfe_by_role
    assert result.counters.nfe_total == fake.n_forwards
    upto_stop = sorted(p for s in result.steps for p in s.chosen if p <= 50)
    assert upto_stop == list(range(40, 51))  # everything before the stop was revealed


def test_stop_as_the_forced_commit_token_ends_before_the_next_block():
    fake, result = run_blocks(TOPK1, 40, 96, stop_ids=(STOP,), overrides={64: STOP})
    assert result.counters.nfe_by_role == {"prefill": 1, "decode": 24, "commit": 1}
    assert len(result.output_ids) == 65 and result.output_ids[-1] == STOP
    assert result.stopped_by == "stop_token"
    assert result.counters.nfe_total == fake.n_forwards


def test_stop_as_the_forced_prefill_token_runs_no_block():
    fake, result = run_blocks(TOPK1, 64, 64, stop_ids=(STOP,), overrides={64: STOP})
    assert result.counters.nfe_by_role == {"prefill": 1}
    assert len(result.output_ids) == 65 and result.output_ids[-1] == STOP
    assert result.counters.nfe_total == fake.n_forwards


def test_k1_identity_holds_with_blocks_and_forced_reveals():
    _, a = run_blocks(TOPK1, 40, 64)
    _, b = run_blocks(build_planner("threshold", tau=2.0), 40, 64)
    assert torch.equal(a.tokens, b.tokens)
    assert [s.chosen for s in a.steps] == [s.chosen for s in b.steps]
```

- [ ] **Step 2: Run the tests**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/integration/test_loop_blocks.py -v`
Expected: all passed (no skips). If any fail, apply the rule in the task intro.

- [ ] **Step 3: Gate**

Run: `cd /c/dev/dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`
Expected: clean and green.

- [ ] **Step 4: Commit**

```bash
cd /c/dev/dllm-planners && git add tests/integration/test_loop_blocks.py && git commit -m "test: pin block-mode loop behaviour (prefill, commit, forced reveals, stop rules)"
```

---
### Task 6: Model registry reader and `WordMap`

**Files:**
- Create: `src/dllm_planners/models/registry.py`, `src/dllm_planners/tokenization/words.py`
- Test: `tests/unit/test_registry.py`, `tests/unit/test_words.py`, `tests/unit/test_words_qwen.py`

`WordMap` definition (PROVISIONAL): a word is a maximal run of non-whitespace characters (`\S+`, Unicode whitespace). Punctuation stays glued to its neighbours: `¿Cómo` is one word and `(hola)` is one word. What counts as a "word" for the project is an open question in the vault; do not treat this as validated.

Two ways to get the true word of each token, both tested to agree on the real tokenizer:
1. `WordMap.from_offsets(text, offsets)`: offsets from a fast tokenizer's `offset_mapping` (works on text the tokenizer encoded itself).
2. `WordMap.from_token_ids(decode, ids)`: for ids that were GENERATED by the model (offsets exist only at encode time and a generated sequence may not be the canonical tokenization). Token spans come from prefix decoding: the span of token `i` is `[len(decode(ids[:i])), len(decode(ids[:i+1])))`. A token that only completes a multi-byte character gets an empty span and inherits the previous token's word. Cost is quadratic in the number of tokens (fine for a few hundred). Special ids (for example the stop token) get no word.

The predicted word start (`is_predicted_word_start`) is the byte-level BPE heuristic: the token string starts with `Ġ`. It is not wired into `StepView` in this plan.

- [ ] **Step 1: Write the failing tests (registry and pure-python word cases)**

```python path=tests/unit/test_registry.py
import pytest

from dllm_planners.models.registry import get_entry, load_registry


def test_registry_lists_the_pinned_models():
    registry = load_registry()
    assert "fast-dllm-v2-1.5b" in registry
    entry = get_entry("fast-dllm-v2-1.5b")
    assert entry["hf_id"] == "Efficient-Large-Model/Fast_dLLM_v2_1.5B"
    assert len(entry["revision"]) == 40
    assert entry["mask_token_id"] == 151665


def test_unknown_model_lists_the_known_keys():
    with pytest.raises(KeyError, match="fast-dllm-v2-1.5b"):
        get_entry("nope")
```

```python path=tests/unit/test_words.py
from dllm_planners.tokenization.words import (
    NO_WORD,
    WordMap,
    is_predicted_word_start,
)


def make_decode(pieces):
    def decode(ids):
        return "".join(pieces[i] for i in ids).replace("Ġ", " ").replace("Ċ", "\n")

    return decode


def word_map(pieces, special=frozenset()):
    return WordMap.from_token_ids(make_decode(pieces), list(range(len(pieces))), special)


def test_one_word_split_in_three_tokens():
    wm = word_map(["Incre", "í", "blemente"])
    assert wm.word_id == (0, 0, 0)
    assert wm.is_word_start == (True, False, False)
    assert wm.words == ("Increíblemente",)


def test_inverted_question_mark_stays_glued_to_its_word():
    wm = word_map(["¿", "C", "ómo", "Ġest", "ás", "?"])
    assert wm.word_id == (0, 0, 0, 1, 1, 1)
    assert wm.is_word_start == (True, False, False, True, False, False)
    assert wm.words == ("¿Cómo", "estás?")


def test_parentheses_and_quotes_are_part_of_words():
    wm = word_map(["(", "hola", ")", 'Ġ"', "casa", '"'])
    assert wm.word_id == (0, 0, 0, 1, 1, 1)
    assert wm.words == ("(hola)", '"casa"')


def test_digits_split_one_per_token_form_one_word():
    wm = word_map(["1", "2", "3", "4"])
    assert wm.word_id == (0, 0, 0, 0)
    assert wm.is_word_start == (True, False, False, False)
    assert wm.words == ("1234",)


def test_whitespace_only_tokens_have_no_word():
    wm = word_map(["Hola", "Ċ", "Ċ", "mundo"])
    assert wm.word_id == (0, NO_WORD, NO_WORD, 1)
    assert wm.is_word_start == (True, False, False, True)


def test_special_ids_get_no_word_and_do_not_shift_the_others():
    wm = word_map(["Ġhola", "Ġmundo", "<|im_end|>"], special=frozenset({2}))
    assert wm.word_id == (0, 1, NO_WORD)
    assert wm.is_word_start == (True, True, False)
    assert wm.words == ("hola", "mundo")


def test_a_character_split_across_byte_tokens_inherits_the_word():
    pieces = [b"Incre", b"\xc3", b"\xad", b"blemente"]

    def decode(ids):
        return b"".join(pieces[i] for i in ids).decode("utf-8", errors="replace")

    wm = WordMap.from_token_ids(decode, [0, 1, 2, 3])
    assert wm.word_id == (0, 0, 0, 0)
    assert wm.is_word_start == (True, False, False, False)
    assert wm.words == ("Increíblemente",)


def test_from_offsets_with_a_leading_space_inside_the_token_span():
    wm = WordMap.from_offsets("ab cd", [(0, 2), (2, 5)])
    assert wm.word_id == (0, 1)
    assert wm.is_word_start == (True, True)


def test_from_offsets_empty_span_continues_the_previous_token():
    wm = WordMap.from_offsets("ab", [(0, 1), (1, 1), (1, 2)])
    assert wm.word_id == (0, 0, 0)
    assert wm.is_word_start == (True, False, False)


def test_empty_input():
    wm = WordMap.from_token_ids(make_decode([]), [])
    assert wm.word_id == () and wm.is_word_start == () and wm.words == ()


def test_predicted_word_start_uses_the_byte_level_space_marker():
    assert is_predicted_word_start("Ġcasa")
    assert not is_predicted_word_start("casa")
    assert not is_predicted_word_start("Ċ")
```

- [ ] **Step 2: Run to verify failure**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_registry.py tests/unit/test_words.py -v`
Expected: collection errors `ModuleNotFoundError` for `registry` and `words`.

- [ ] **Step 3: Implement the registry reader**

```python path=src/dllm_planners/models/registry.py
"""Read configs/models.yaml (the model registry, ADR-0010 and ADR-0011)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
REGISTRY_PATH = ROOT / "configs" / "models.yaml"


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data["models"]


def get_entry(key: str, path: Path = REGISTRY_PATH) -> dict[str, Any]:
    registry = load_registry(path)
    if key not in registry:
        raise KeyError(f"unknown model {key!r}; known: {', '.join(sorted(registry))}")
    return registry[key]
```

- [ ] **Step 4: Implement `WordMap`**

```python path=src/dllm_planners/tokenization/words.py
"""Token-to-word mapping.

PROVISIONAL: a "word" is a maximal run of non-whitespace characters (`\\S+`), so punctuation
stays glued to its neighbours ("¿Cómo" is one word, "(hola)" is one word). What a word should be
for this project is an open question (vault: open-questions); this is not a validated definition.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

NO_WORD = -1
BYTE_LEVEL_SPACE = "Ġ"
_WORD_RE = re.compile(r"\S+")


def is_predicted_word_start(piece: str) -> bool:
    """Byte-level BPE heuristic: a token string starting with 'Ġ' starts a word. It fails for
    punctuation glued to a word and for digits [hypothesis: see the vault tokenizer notes]."""
    return piece.startswith(BYTE_LEVEL_SPACE)


@dataclass(frozen=True)
class WordMap:
    word_id: tuple[int, ...]  # per token; NO_WORD for whitespace-only and special tokens
    is_word_start: tuple[bool, ...]  # first token of each word
    words: tuple[str, ...]  # the words of the text, in order

    @classmethod
    def from_offsets(cls, text: str, offsets: Sequence[tuple[int, int]]) -> WordMap:
        """True words from character spans, one `(start, end)` per token.

        A token belongs to the word of its first non-whitespace character. An empty span (the
        second half of a multi-byte character) continues the previous token's word."""
        spans = [m.span() for m in _WORD_RE.finditer(text)]
        word_of_char = [NO_WORD] * len(text)
        for word, (start, end) in enumerate(spans):
            for char in range(start, end):
                word_of_char[char] = word
        ids: list[int] = []
        for start, end in offsets:
            end = min(end, len(text))
            if start >= end:
                ids.append(ids[-1] if ids else NO_WORD)
                continue
            ids.append(
                next(
                    (word_of_char[c] for c in range(start, end) if word_of_char[c] != NO_WORD),
                    NO_WORD,
                )
            )
        seen: set[int] = set()
        starts: list[bool] = []
        for word in ids:
            starts.append(word != NO_WORD and word not in seen)
            seen.add(word)
        return cls(tuple(ids), tuple(starts), tuple(text[s:e] for s, e in spans))

    @classmethod
    def from_token_ids(
        cls,
        decode: Callable[[Sequence[int]], str],
        ids: Sequence[int],
        special_ids: Collection[int] = frozenset(),
    ) -> WordMap:
        """True words for generated ids, using prefix decoding for the token spans."""
        body = [i for i in ids if i not in special_ids]
        if not body:
            return cls((NO_WORD,) * len(ids), (False,) * len(ids), ())
        text = decode(body)
        ends = [len(decode(body[: i + 1])) for i in range(len(body))]
        starts = [0, *ends[:-1]]
        inner = cls.from_offsets(text, list(zip(starts, ends, strict=True)))
        word_id: list[int] = []
        is_start: list[bool] = []
        k = 0
        for tok in ids:
            if tok in special_ids:
                word_id.append(NO_WORD)
                is_start.append(False)
            else:
                word_id.append(inner.word_id[k])
                is_start.append(inner.is_word_start[k])
                k += 1
        return cls(tuple(word_id), tuple(is_start), inner.words)
```

- [ ] **Step 5: Run the pure-python tests**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_registry.py tests/unit/test_words.py -v`
Expected: all passed.

- [ ] **Step 6: Write the real-tokenizer tests (tokenizer only, no weights)**

These tests load only the tokenizer from the local HF cache (`local_files_only=True`). On machines without the snapshot they skip. On a machine where the snapshot is cached (`HF_HOME` set in `.env`, or the default cache) they MUST pass: a skip there means `.env` or the cache is not being picked up and counts as a failure.

```python path=tests/unit/test_words_qwen.py
import pytest

from dllm_planners.models.registry import get_entry
from dllm_planners.tokenization.words import WordMap, is_predicted_word_start

ENTRY = get_entry("fast-dllm-v2-1.5b")
AGREEMENT_TEXTS = [
    "Increíblemente",
    "¿Cómo estás?",
    '(hola) "casa"',
    "1234",
    "hola 🙂 mundo",
    "Hola mundo.\n\nAdiós, amigo",
]


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            ENTRY["hf_id"], revision=ENTRY["revision"], local_files_only=True
        )
    except OSError as err:
        pytest.skip(f"tokenizer snapshot not in the local HF cache: {err}")


def encode(tok, text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]


def decode_fn(tok):
    return lambda ids: tok.decode(ids, clean_up_tokenization_spaces=False)


@pytest.mark.parametrize("text", AGREEMENT_TEXTS)
def test_offset_mapping_and_prefix_decoding_agree(tok, text):
    ids, offsets = encode(tok, text)
    by_offsets = WordMap.from_offsets(text, offsets)
    by_decode = WordMap.from_token_ids(decode_fn(tok), ids)
    assert by_decode.word_id == by_offsets.word_id
    assert by_decode.is_word_start == by_offsets.is_word_start
    assert by_decode.words == by_offsets.words


def test_increiblemente_is_one_word(tok):
    ids, offsets = encode(tok, "Increíblemente")
    wm = WordMap.from_offsets("Increíblemente", offsets)
    assert set(wm.word_id) == {0}
    assert wm.words == ("Increíblemente",)
    assert sum(wm.is_word_start) == 1


def test_inverted_question_and_question_mark_make_two_words(tok):
    text = "¿Cómo estás?"
    _, offsets = encode(tok, text)
    wm = WordMap.from_offsets(text, offsets)
    assert wm.words == ("¿Cómo", "estás?")
    assert set(wm.word_id) == {0, 1}
    assert sum(wm.is_word_start) == 2


def test_parentheses_and_quotes_make_two_words(tok):
    text = '(hola) "casa"'
    _, offsets = encode(tok, text)
    wm = WordMap.from_offsets(text, offsets)
    assert wm.words == ("(hola)", '"casa"')
    assert set(wm.word_id) == {0, 1}


def test_digits_are_split_one_per_token_but_form_one_word(tok):
    ids, offsets = encode(tok, "1234")
    wm = WordMap.from_offsets("1234", offsets)
    assert len(ids) == 4  # the Qwen pre-tokenizer isolates single digits
    assert wm.word_id == (0, 0, 0, 0)
    assert wm.is_word_start == (True, False, False, False)


def test_predicted_word_start_marks_the_first_piece_of_the_second_word(tok):
    ids, _ = encode(tok, "Hola mundo")
    flags = [is_predicted_word_start(p) for p in tok.convert_ids_to_tokens(ids)]
    assert flags[0] is False
    assert flags.count(True) == 1
```

- [ ] **Step 7: Run them, requiring a real pass**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_words_qwen.py -v -rs`
Expected: all passed, 0 skipped. If any are skipped, the HF cache was not found: check that `.env` exists and sets `HF_HOME` to the folder holding the snapshot (or that the snapshot is in the default cache), then rerun; report if still skipped. If `test_offset_mapping_and_prefix_decoding_agree` fails for a text, STOP and report the printed difference (it means the prefix-decode span trick disagrees with the tokenizer offsets for that text); do not loosen the test.

- [ ] **Step 8: Gate**

Run: `cd /c/dev/dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`
Expected: clean and green (the Qwen tests count as passed).

- [ ] **Step 9: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/models/registry.py src/dllm_planners/tokenization/words.py tests/unit/test_registry.py tests/unit/test_words.py tests/unit/test_words_qwen.py && git commit -m "feat: add model registry reader and WordMap (provisional word definition)"
```

---

### Task 7: Trace v0 (manifest, result.json, steps.jsonl, reader)

**Files:**
- Create: `src/dllm_planners/trace/manifest.py`, `src/dllm_planners/trace/sample.py`, `src/dllm_planners/trace/io.py`
- Test: `tests/unit/test_trace.py`

Layout (one level only, always full):

```
runs/<run_id>/manifest.json
runs/<run_id>/samples/<sample_id>/steps.jsonl    one line per forward (prefill, decode, commit)
runs/<run_id>/samples/<sample_id>/result.json    per-token table plus totals
```

The design note's `config.resolved.yaml`, `summary.json`, `candidates.npz` and `.gz` are left out on purpose (the manifest carries the config, `result.json` the totals; one level, plain JSON). Section 4.6 viewer needs are covered: canvas reconstruction from `chosen` + `tok`, `reveal_fwd`/`reveal_group`, `word_id_true`, `cand`/`conf`/`top_ids`, cumulative cost per forward. Every steps row and `result.json` carry `schema_version: "trace/0"`; the manifest carries it too. JSON is strict (`allow_nan=False`), because the web viewer uses `JSON.parse`, which rejects `NaN` and `Infinity`.

- [ ] **Step 1: Write the failing tests**

```python path=tests/unit/test_trace.py
import dataclasses
import json
from datetime import UTC, datetime

import pytest

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.models.registry import get_entry
from dllm_planners.tokenization.words import is_predicted_word_start
from dllm_planners.trace.io import (
    read_manifest,
    read_result,
    read_steps,
    write_manifest,
    write_sample,
)
from dllm_planners.trace.manifest import SCHEMA_VERSION, build_manifest, make_run_id
from dllm_planners.trace.sample import build_result
from tests.support.helpers import make_prompt

STOP = 30
N_PROMPT = 40


def make_decoded(*, stop_ids=(), overrides=None):
    fake = FakeAdapter(blocks=True, stop_ids=stop_ids, overrides=overrides)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    result = decode(
        fake, build_planner("top-k", k=3), AbsoluteAlignedBlocks(), stop, make_prompt(N_PROMPT), 64
    )
    sample = build_result(
        result,
        tokenizer=FakeTokenizer(),
        sample_id="s0",
        prompt_text="prompt",
        special_ids=frozenset(fake.spec.stop_ids),
    )
    return result, sample


@pytest.fixture
def decoded():
    """A run that ends on a stop token revealed at position 50."""
    return make_decoded(stop_ids=(STOP,), overrides={50: STOP})


def test_steps_and_result_round_trip(tmp_path, decoded):
    result, sample = decoded
    run_dir = tmp_path / "run"
    write_manifest(run_dir, {"schema_version": SCHEMA_VERSION, "run_id": "r"})
    sample_dir = write_sample(run_dir, "s0", result.steps, sample)
    assert read_manifest(run_dir)["run_id"] == "r"
    expected_steps = [
        json.loads(json.dumps({"schema_version": SCHEMA_VERSION, **dataclasses.asdict(s)}))
        for s in result.steps
    ]
    assert read_steps(sample_dir) == expected_steps
    assert read_result(sample_dir) == json.loads(json.dumps(sample))


def test_result_tokens_cover_every_generated_position_once(decoded):
    result, sample = decoded
    positions = [t["pos"] for t in sample["tokens"]]
    assert positions == list(range(N_PROMPT, len(result.output_ids)))
    for token in sample["tokens"]:
        step = result.steps[token["reveal_fwd"]]
        assert step.fwd == token["reveal_fwd"]
        assert token["pos"] in step.chosen
        assert token["id"] == result.output_ids[token["pos"]]
    assert sample["stopped_by"] == "stop_token"
    assert sample["tokens"][-1]["id"] == STOP


def test_totals_match_the_counters(decoded):
    result, sample = decoded
    totals = sample["totals"]
    n = result.n_generated
    assert totals["nfe_total"] == result.counters.nfe_total
    assert totals["nfe_decode"] == result.counters.nfe_decode
    assert totals["nfe_per_token"] == pytest.approx(result.counters.nfe_total / n)
    assert totals["tokens_processed_per_token"] == pytest.approx(
        result.counters.tokens_processed / n
    )
    assert totals["wall_s"] == result.wall_s
    assert totals["nfe_by_role"] == result.counters.nfe_by_role


def test_word_fields_follow_the_tokenizer_and_skip_the_stop_token(decoded):
    _, sample = decoded
    tokens = sample["tokens"]
    assert tokens[-1]["word_id_true"] is None and tokens[-1]["is_word_start_true"] is False
    for token in tokens[1:-1]:  # the first token starts a word whatever its piece looks like
        assert token["is_word_start_true"] == is_predicted_word_start(token["piece"])
        assert token["word_id_true"] is not None


def test_forced_flag_marks_commit_tokens():
    result, sample = make_decoded()  # no stop: two blocks, two commit forwards
    commit_positions = {pos for s in result.steps if s.role == "commit" for pos in s.chosen}
    assert commit_positions == {64, 96}
    assert commit_positions == {t["pos"] for t in sample["tokens"] if t["forced"]}
    assert sample["stopped_by"] == "length"


def test_reader_rejects_an_unknown_schema(tmp_path):
    write_manifest(tmp_path / "run", {"schema_version": "other/1"})
    with pytest.raises(ValueError, match="schema"):
        read_manifest(tmp_path / "run")


def test_reader_tolerates_new_fields(tmp_path, decoded):
    result, sample = decoded
    sample_dir = write_sample(tmp_path / "run", "s0", result.steps, sample)
    path = sample_dir / "steps.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["future_field"] = [1, 2, 3]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert read_steps(sample_dir)[0]["future_field"] == [1, 2, 3]


def test_writer_refuses_nan(tmp_path):
    with pytest.raises(ValueError):
        write_manifest(tmp_path / "run", {"schema_version": SCHEMA_VERSION, "x": float("nan")})


def test_writer_refuses_to_overwrite_a_run(tmp_path):
    write_manifest(tmp_path / "run", {"schema_version": SCHEMA_VERSION})
    with pytest.raises(FileExistsError):
        write_manifest(tmp_path / "run", {"schema_version": SCHEMA_VERSION})


def test_make_run_id_is_utc_stamped_and_slugged():
    now = datetime(2026, 10, 19, 12, 30, 5, tzinfo=UTC)
    assert make_run_id("Fast dLLM v2/thr 0.9", now) == "20261019-123005-fast-dllm-v2-thr-0.9"


def test_build_manifest_has_the_design_note_fields():
    fake = FakeAdapter()
    planner = build_planner("threshold", tau=0.9)
    manifest = build_manifest(
        run_id="20261019-123005-x",
        model_key="fast-dllm-v2-1.5b",
        model_entry=get_entry("fast-dllm-v2-1.5b"),
        spec=fake.spec,
        vocab_size=151936,
        mask_token="|<MASK>|",
        dtype={
            "requested": "bf16",
            "effective": "torch.bfloat16",
            "softmax_dtype": "native",
            "attn_impl": "sdpa",
        },
        regime={"block_size": 32, "window_size": 8, "cache_mode": "none", "max_new_tokens": 64},
        planner=planner.describe(),
        sampling={"temperature": 0, "top_p": None, "seed": 0},
        dataset={"name": "cli", "split": None, "n": 1, "prompt_ids": [[1, 2, 3]]},
    )
    assert manifest["schema_version"] == "trace/0"
    assert manifest["planner"]["count"] == {"rule": "threshold", "params": {"tau": 0.9}}
    assert manifest["model"]["revision"] == get_entry("fast-dllm-v2-1.5b")["revision"]
    assert manifest["trace_level"] == 2 and manifest["topk"] == 5
    assert set(manifest["git"]) == {"sha", "dirty", "branch"}
    assert {"gpu", "vram_gib", "compute_capability", "driver", "gpu_exclusive"} == set(
        manifest["hardware"]
    )
    assert {"python", "torch", "transformers", "cuda", "harness"} == set(manifest["versions"])
    assert manifest["oracle"] == {"checked": False, "against": None}
    json.dumps(manifest, allow_nan=False)
```

- [ ] **Step 2: Run to verify failure**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_trace.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'dllm_planners.trace.io'`.

- [ ] **Step 3: Implement the manifest module**

```python path=src/dllm_planners/trace/manifest.py
"""Run manifest (schema trace/0, design note section 4.1)."""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from dllm_planners.decoding.types import ModelSpec

SCHEMA_VERSION = "trace/0"
TRACE_LEVEL = 2  # the only level implemented: full (candidates, conf, entropy, top-k)
TOPK = 5
ROOT = Path(__file__).resolve().parents[3]


def make_run_id(slug: str, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    clean = re.sub(r"[^a-z0-9.]+", "-", slug.lower()).strip("-")
    return f"{now:%Y%m%d-%H%M%S}-{clean}"


def _git(*args: str, root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_info(root: Path = ROOT) -> dict[str, Any]:
    status = _git("status", "--porcelain", root=root)
    return {
        "sha": _git("rev-parse", "HEAD", root=root),
        "dirty": None if status is None else bool(status),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD", root=root),
    }


def _nvidia_driver() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = out.stdout.strip().splitlines()
    return lines[0] if lines else None


def hardware_info() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {
            "gpu": None,
            "vram_gib": None,
            "compute_capability": None,
            "driver": None,
            "gpu_exclusive": None,
        }
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu": props.name,
        "vram_gib": round(props.total_memory / 1024**3, 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "driver": _nvidia_driver(),
        "gpu_exclusive": None,  # the 4090 is shared; declare by hand if it matters
    }


def version_info() -> dict[str, Any]:
    import torch
    import transformers

    try:
        harness = metadata.version("dllm-planners")
    except metadata.PackageNotFoundError:
        harness = None
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "harness": harness,
    }


def build_manifest(
    *,
    run_id: str,
    model_key: str,
    model_entry: dict[str, Any],
    spec: ModelSpec,
    vocab_size: int | None,
    mask_token: str | None,
    dtype: dict[str, Any],
    regime: dict[str, Any],
    planner: dict[str, Any],
    sampling: dict[str, Any],
    dataset: dict[str, Any],
    now: datetime | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": (now or datetime.now(UTC)).isoformat(),
        "git": git_info(),
        "model": {
            "key": model_key,
            "hf_id": model_entry["hf_id"],
            "revision": model_entry["revision"],
            "paradigm": model_entry["paradigm"],
            "mask_id": spec.mask_id,
            "mask_token": mask_token,
            "stop_ids": list(spec.stop_ids),
            "vocab_size": vocab_size,
        },
        "dtype": dtype,
        "regime": regime,
        "planner": planner,
        "sampling": sampling,
        "trace_level": TRACE_LEVEL,
        "topk": TOPK,
        "hardware": hardware_info(),
        "versions": version_info(),
        "dataset": dataset,
        "oracle": {"checked": False, "against": None},
    }
```

- [ ] **Step 4: Implement the result builder**

```python path=src/dllm_planners/trace/sample.py
"""Build the content of result.json (per-token table plus totals) from a DecodeResult."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any, Protocol

from dllm_planners.decoding.records import DecodeResult
from dllm_planners.tokenization.words import NO_WORD, WordMap
from dllm_planners.trace.manifest import SCHEMA_VERSION


class TokenizerLike(Protocol):
    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str]: ...

    def decode(self, ids: Sequence[int], **kwargs: Any) -> str: ...


def _reveal_table(result: DecodeResult) -> dict[int, tuple[int, int | None, float, int, bool]]:
    table: dict[int, tuple[int, int | None, float, int, bool]] = {}
    for step in result.steps:
        for j, pos in enumerate(step.chosen):
            table[pos] = (
                step.fwd,
                step.group,
                step.chosen_conf[j],
                step.chosen_rank[j],
                step.why[j].startswith("forced:"),
            )
    return table


def build_result(
    result: DecodeResult,
    *,
    tokenizer: TokenizerLike,
    sample_id: str,
    prompt_text: str,
    special_ids: Collection[int] = frozenset(),
) -> dict[str, Any]:
    prompt_len = result.prompt_len
    generated = list(result.output_ids[prompt_len:])
    reveals = _reveal_table(result)
    pieces = tokenizer.convert_ids_to_tokens(generated) if generated else []
    words = WordMap.from_token_ids(
        lambda ids: tokenizer.decode(ids, clean_up_tokenization_spaces=False),
        generated,
        special_ids,
    )
    tokens = []
    for i, tok in enumerate(generated):
        pos = prompt_len + i
        if pos not in reveals:
            raise ValueError(f"position {pos} is in the output but was never revealed")
        fwd, group, conf, rank, forced = reveals[pos]
        tokens.append(
            {
                "pos": pos,
                "id": tok,
                "piece": pieces[i],
                "reveal_fwd": fwd,
                "reveal_group": group,
                "conf": conf,
                "rank": rank,
                "forced": forced,
                "word_id_true": None if words.word_id[i] == NO_WORD else words.word_id[i],
                "is_word_start_true": words.is_word_start[i],
            }
        )
    n = max(len(generated), 1)
    counters = result.counters
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_id,
        "prompt_ids": list(result.output_ids[:prompt_len]),
        "prompt_text": prompt_text,
        "output_ids": generated,
        "output_text": tokenizer.decode(generated, clean_up_tokenization_spaces=False),
        "stopped_by": result.stopped_by,
        "tokens": tokens,
        "totals": {
            "n_generated": len(generated),
            "nfe_decode": counters.nfe_decode,
            "nfe_total": counters.nfe_total,
            "nfe_by_role": dict(counters.nfe_by_role),
            "nfe_per_token": counters.nfe_total / n,
            "tokens_processed_per_token": counters.tokens_processed / n,
            "t_forward_s": counters.t_forward_s,
            "wall_s": result.wall_s,
        },
    }
```

- [ ] **Step 5: Implement the reader and writer**

```python path=src/dllm_planners/trace/io.py
"""Write and read trace v0 files. Plain stdlib json; strict (no NaN or Infinity)."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dllm_planners.decoding.records import StepRecord
from dllm_planners.trace.manifest import SCHEMA_VERSION

SCHEMA_PREFIX = "trace/"


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def _check_schema(data: dict[str, Any], where: str) -> None:
    version = str(data.get("schema_version", ""))
    if not version.startswith(SCHEMA_PREFIX):
        raise ValueError(f"{where}: unsupported schema_version {version!r}")


def write_manifest(run_dir: Path, manifest: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=False)
    path = run_dir / "manifest.json"
    path.write_text(_dumps(manifest) + "\n", encoding="utf-8")
    return path


def write_sample(
    run_dir: Path, sample_id: str, steps: Sequence[StepRecord], result: dict[str, Any]
) -> Path:
    sample_dir = run_dir / "samples" / sample_id
    sample_dir.mkdir(parents=True, exist_ok=False)
    lines = [_dumps({"schema_version": SCHEMA_VERSION, **dataclasses.asdict(s)}) for s in steps]
    (sample_dir / "steps.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (sample_dir / "result.json").write_text(_dumps(result) + "\n", encoding="utf-8")
    return sample_dir


def read_manifest(run_dir: Path) -> dict[str, Any]:
    data = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    _check_schema(data, "manifest.json")
    return data


def read_steps(sample_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate((sample_dir / "steps.jsonl").read_text("utf-8").splitlines()):
        row = json.loads(line)
        _check_schema(row, f"steps.jsonl line {number + 1}")
        rows.append(row)
    return rows


def read_result(sample_dir: Path) -> dict[str, Any]:
    data = json.loads((sample_dir / "result.json").read_text(encoding="utf-8"))
    _check_schema(data, "result.json")
    return data
```

- [ ] **Step 6: Run the trace tests**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/unit/test_trace.py -v`
Expected: all passed. Notes for debugging only: `test_writer_refuses_to_overwrite_a_run` expects `FileExistsError` from `mkdir(exist_ok=False)`; `test_writer_refuses_nan` expects `ValueError` from `json.dumps(allow_nan=False)`; the `write_manifest` call creates the directory before dumping, which is fine for the NaN test because it uses a fresh `tmp_path`.

- [ ] **Step 7: Gate**

Run: `cd /c/dev/dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`
Expected: clean and green.

- [ ] **Step 8: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/trace/manifest.py src/dllm_planners/trace/sample.py src/dllm_planners/trace/io.py tests/unit/test_trace.py && git commit -m "feat: add trace v0 manifest, result.json builder, steps.jsonl writer and reader"
```

---
### Task 8: Fast-dLLM v2 adapter and the CPU oracle test

**Files:**
- Create: `src/dllm_planners/models/fast_dllm_v2.py`
- Create: `tests/support/official_v2.py`, `tests/support/stub_v2_model.py`
- Test: `tests/oracle/test_fast_dllm_v2_stub.py`

No real weights are loaded in this task. Correctness is checked against a verbatim, batch-1, greedy, `use_block_cache=False` transcription of the official `generate()` (`tests/support/official_v2.py`, copied from `modeling.py` L653-822 with `self` renamed to `model`), run on a deterministic CPU stub model whose logits depend on the cache contents, the fed tokens and the row, so feeding a wrong window or a wrong cache length changes the output. The harness (adapter + loop) must produce the same ids and the same number of forward calls as the official loop for prompt lengths 5, 31, 32, 33, 40, 63, 64, 70, tau in {1.0, 0.5}, with and without early stop tokens, in fp32 and fp16.

What the adapter does, line by line against the official code (all [sourced: modeling.py]):
- `prefill`: only when `len > 32` (L684); forward over `ids[: len // 32 * 32]` with `use_cache=True, update_past_key_values=True, block_size=32` (L685-690); if `len % 32 == 0` the argmax of the LAST logit becomes a forced token appended after the prompt (L698-699).
- `forward_window`: forward over `tokens[block_start:block_end]` (= `x_t[:, -32:]`), `use_cache=True`, `past_key_values=state.cache`, `update_past_key_values=False`, NO `block_size`, `position_ids` or `cache_position` arguments (L790-794); shift `cat([logits[:, :1], logits[:, :-1]])` (L795), slice to the window (L798); `softmax` over the sliced logits in the model dtype (L839-841); `x_1 = argmax(p)`; confidence = `p[x_1]`; candidates are the masked positions of the window.
- `after_window` (commit): forward over the full block with `update_past_key_values=True, block_size=32` (L730-735); forced token = argmax of the LAST logit, no shift (L745-746), appended at `block_end`.
- The cache is `None` until a forward returns one (L704: `past_key_values = None` when `len <= 32`), then the object returned by `output.past_key_values` is threaded through. Never build a `DynamicCache` here. With `len == 32` there is no prefill, so the first block is fed without the prompt (an official quirk this reproduces by construction).
- `exclude_mask_logit` (default `False`, to keep parity): sets the mask-id logit to `-inf` before choosing. The design note recorded a hang when the official loop predicted the mask id with random weights; `DecodeState.reveal` also refuses to reveal the mask id.

- [ ] **Step 1: Write the stub model and the official-loop transcription**

```python path=tests/support/stub_v2_model.py
"""A deterministic CPU stand-in for Fast_dLLM_QwenForCausalLM.forward (not a real model).

Logits depend on (cache contents, fed tokens, row index), so a wrong window or a wrong cache
changes the output. The mask id is never predicted unless `mask_logit` says so; the stop id is
predicted only on a `stop_rate` fraction of rows.
"""

from types import SimpleNamespace

import torch


class StubCache:
    def __init__(self) -> None:
        self.tokens: list[int] = []

    def get_seq_length(self) -> int:
        return len(self.tokens)


class StubV2Model:
    def __init__(
        self,
        *,
        vocab: int = 64,
        mask_id: int = 63,
        stop_id: int = 62,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        stop_rate: float = 0.0,
        mask_logit: float = -1e4,
    ) -> None:
        self.vocab = vocab
        self.mask_id = mask_id
        self.stop_id = stop_id
        self.dtype = dtype
        self.seed = seed
        self.stop_rate = stop_rate
        self.mask_logit = mask_logit
        self.n_calls = 0

    def _row(self, prefix: tuple[int, ...], ids: tuple[int, ...], j: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed((hash((prefix, ids, j)) ^ self.seed) % (2**63))
        scale = 0.5 + 3.0 * torch.rand(1, generator=gen).item()
        row = torch.randn(self.vocab, generator=gen) * scale
        row[self.mask_id] = self.mask_logit
        stop_hit = torch.rand(1, generator=gen).item() < self.stop_rate
        row[self.stop_id] = row.max() + 2.0 if stop_hit else -1e4
        return row

    def forward(
        self,
        input_ids=None,
        use_cache=None,
        past_key_values=None,
        update_past_key_values=False,
        block_size=32,
        **_kwargs,
    ):
        self.n_calls += 1
        if use_cache and past_key_values is None:
            past_key_values = StubCache()
        prefix = tuple(past_key_values.tokens) if past_key_values is not None else ()
        ids = tuple(input_ids[0].tolist())
        rows = [self._row(prefix, ids, j) for j in range(len(ids))]
        logits = torch.stack(rows).unsqueeze(0).to(self.dtype)
        if update_past_key_values and past_key_values is not None:
            past_key_values.tokens.extend(ids)
        return SimpleNamespace(
            logits=logits, past_key_values=past_key_values if use_cache else None
        )

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
```

```python path=tests/support/official_v2.py
"""Transcription of Fast_dLLM_QwenForCausalLM.generate() for batch size 1, temperature 0,
use_block_cache=False, no scores or hidden states.

Source: Efficient-Large-Model/Fast_dLLM_v2_1.5B, revision 25093b6f63300adfd57f72145083c8a528fe4f16,
modeling.py L653-822 plus sample_with_top_p (temperature == 0 branch). Only `self` became `model`
and the model-specific defaults became arguments. Keep it verbatim: it is the oracle.
"""

import torch


def official_generate(
    model,
    input_ids,
    max_new_tokens,
    threshold,
    *,
    mask_id,
    stop_token,
    block_size=32,
    small_block_size=8,
):
    num_blocks = max_new_tokens // block_size
    original_input_length = input_ids.shape[1]

    if input_ids.shape[1] > block_size:
        output = model.forward(
            input_ids=input_ids[:, : (input_ids.shape[1] // block_size * block_size)],
            use_cache=True,
            update_past_key_values=True,
            block_size=block_size,
        )
        logits, past_key_values = output.logits, output.past_key_values

        if input_ids.shape[1] % block_size == 0:
            next_token = logits[:, -1:, :].argmax(dim=-1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
    else:
        past_key_values = None

    num_small_blocks = block_size // small_block_size

    for _block_idx in range(num_blocks):
        if stop_token in input_ids[:, original_input_length:]:
            break
        prompt_length = input_ids.shape[1]
        x_init = mask_id * torch.ones(
            (input_ids.shape[0], block_size - prompt_length % block_size),
            device=input_ids.device,
            dtype=torch.long,
        )
        x_init = torch.cat([input_ids, x_init], dim=1)

        x_t = x_init.clone()

        while True:
            if stop_token in x_t[:, prompt_length:]:
                stop_token_idx = (x_t[:, prompt_length:] == stop_token).nonzero()[0][1]
                if (x_t[:, prompt_length : prompt_length + stop_token_idx] == mask_id).sum() == 0:
                    break
            mask_idx = x_t[:, -block_size:] == mask_id

            if mask_idx.sum() == 0:
                output = model.forward(
                    input_ids=x_t[:, -block_size:],
                    use_cache=True,
                    past_key_values=past_key_values,
                    update_past_key_values=True,
                    block_size=block_size,
                )
                logits, past_key_values = output.logits, output.past_key_values
                next_token = logits[:, -1:, :].argmax(dim=-1)
                x_t = torch.cat([x_t, next_token], dim=1)
                break

            for small_block_idx in range(num_small_blocks):
                small_block_start_idx = small_block_idx * small_block_size
                small_block_end_idx = small_block_start_idx + small_block_size

                start = -block_size + small_block_start_idx
                end = (
                    None if block_size == small_block_end_idx else -block_size + small_block_end_idx
                )

                while True:
                    mask_idx = x_t[:, -block_size:] == mask_id
                    if mask_idx[:, start:end].sum() == 0:
                        break
                    if stop_token in x_t[:, prompt_length:]:
                        stop_token_idx = (x_t[:, prompt_length:] == stop_token).nonzero()[0][1]
                        if (
                            x_t[:, prompt_length : prompt_length + stop_token_idx] == mask_id
                        ).sum() == 0:
                            break

                    output = model.forward(
                        input_ids=x_t[:, -block_size:],
                        use_cache=True,
                        past_key_values=past_key_values,
                        update_past_key_values=False,
                    )
                    logits = output.logits
                    logits = torch.cat([logits[:, :1, :], logits[:, :-1, :]], dim=1)
                    logits = logits[:, start:end]

                    p_1t = torch.softmax(logits, dim=-1)
                    x_1 = p_1t.argmax(dim=-1)
                    x1_p = torch.squeeze(
                        torch.gather(p_1t, dim=-1, index=torch.unsqueeze(x_1, -1)), -1
                    )
                    x1_p = torch.where(mask_idx[:, start:end], x1_p, -torch.inf)

                    unmask_idx = x1_p > threshold
                    max_prob_idx = x1_p.argmax(dim=-1)
                    unmask_idx[torch.arange(x_1.shape[0]), max_prob_idx] = True
                    unmask_idx = unmask_idx & mask_idx[:, start:end]

                    x_t[:, start:end][unmask_idx] = x_1[unmask_idx]

        input_ids = x_t

    if stop_token in input_ids[:, original_input_length:]:
        stop_token_idx = (input_ids[:, original_input_length:] == stop_token).nonzero()[0][1]
        input_ids = input_ids[:, : stop_token_idx + original_input_length + 1]

    return input_ids
```

- [ ] **Step 2: Write the failing tests**

```python path=tests/oracle/test_fast_dllm_v2_stub.py
import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Counters, DecodeState
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fast_dllm_v2 import FastDLLMv2Adapter
from tests.support.official_v2 import official_generate
from tests.support.stub_v2_model import StubV2Model

MASK = 63
STOP = 62
VOCAB = 64


def raw_prompt(n):
    return (torch.arange(n) * 7 % 50) + 1  # ids 1..50: never mask or stop


def run_both(n_prompt, max_new, tau, *, stop_rate, dtype, seed):
    model = StubV2Model(
        vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=dtype, seed=seed, stop_rate=stop_rate
    )
    ids = raw_prompt(n_prompt)
    official = official_generate(
        model, ids.unsqueeze(0), max_new, tau, mask_id=MASK, stop_token=STOP
    )
    official_calls = model.n_calls
    model.n_calls = 0
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=MASK)
    planner = build_planner("threshold", tau=tau)
    result = decode(adapter, planner, AbsoluteAlignedBlocks(), stop, ids, max_new)
    return official[0].tolist(), official_calls, result, model.n_calls


@pytest.mark.parametrize("n_prompt", [5, 31, 32, 33, 40, 63, 64, 70])
@pytest.mark.parametrize("tau", [1.0, 0.5])
@pytest.mark.parametrize("max_new", [32, 64, 96])
@pytest.mark.parametrize("stop_rate", [0.0, 0.08])
def test_harness_matches_the_official_loop_fp32(n_prompt, tau, max_new, stop_rate):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, tau, stop_rate=stop_rate, dtype=torch.float32, seed=n_prompt
    )
    assert list(result.output_ids) == ids
    assert result.counters.nfe_total == official_calls == harness_calls


@pytest.mark.parametrize("n_prompt", [40, 64])
@pytest.mark.parametrize("tau", [1.0, 0.9, 0.5])
@pytest.mark.parametrize("stop_rate", [0.0, 0.08])
def test_harness_matches_the_official_loop_fp16(n_prompt, tau, stop_rate):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, 64, tau, stop_rate=stop_rate, dtype=torch.float16, seed=3
    )
    assert list(result.output_ids) == ids
    assert result.counters.nfe_total == official_calls == harness_calls


def test_stop_rate_controls_how_runs_end():
    endings0 = set()
    endings1 = set()
    for seed in range(5):
        endings0.add(
            run_both(40, 96, 0.5, stop_rate=0.0, dtype=torch.float32, seed=seed)[2].stopped_by
        )
        endings1.add(
            run_both(40, 96, 0.5, stop_rate=0.08, dtype=torch.float32, seed=seed)[2].stopped_by
        )
    assert endings0 == {"length"}
    assert "stop_token" in endings1


def make_state_with_cache(adapter, n_prompt):
    ids = raw_prompt(n_prompt)
    pre = adapter.prefill(ids)
    state = DecodeState(tokens=ids, prompt_len=n_prompt, cache=pre.cache, counters=Counters())
    state, windows = AbsoluteAlignedBlocks().open_block(state, 0, MASK, 64)
    return state, windows


def test_view_keeps_the_softmax_dtype_and_upcasts_the_trace_fields():
    model = StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=torch.float16)
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
    state, windows = make_state_with_cache(adapter, 40)
    view = adapter.forward_window(state, windows[1])  # window [40, 48)
    assert view.pos.tolist() == list(range(40, 48))
    assert view.conf.dtype == torch.float16  # compared against tau in this dtype
    assert view.entropy.dtype == torch.float32 and view.top_p.dtype == torch.float32
    assert view.top_ids.shape == (8, 5)
    assert view.cost.q_tokens == 32 and view.cost.n_ctx == 64  # 32 cached + 32 fed


def test_softmax_dtype_override_changes_the_confidence_dtype():
    model = StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=torch.float16)
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP, softmax_dtype=torch.float32)
    state, windows = make_state_with_cache(adapter, 40)
    assert adapter.forward_window(state, windows[1]).conf.dtype == torch.float32


def test_mask_guard_and_optional_exclusion():
    model = StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP, mask_logit=50.0)
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    planner = build_planner("threshold", tau=0.5)
    plain = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
    with pytest.raises(ValueError, match="mask id"):
        decode(plain, planner, AbsoluteAlignedBlocks(), stop, raw_prompt(40), 32)
    guarded = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP, exclude_mask_logit=True)
    result = decode(guarded, planner, AbsoluteAlignedBlocks(), stop, raw_prompt(40), 32)
    assert MASK not in result.output_ids


def test_spec_matches_the_registry_values():
    adapter = FastDLLMv2Adapter(StubV2Model(), mask_id=151665)
    assert adapter.spec.mask_id == 151665
    assert adapter.spec.stop_ids == (151645,)
    assert adapter.spec.native_block == 32 and adapter.spec.logit_shift is True
```

- [ ] **Step 3: Run to verify failure**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/oracle/test_fast_dllm_v2_stub.py -v -x`
Expected: collection error `ModuleNotFoundError: No module named 'dllm_planners.models.fast_dllm_v2'`.

- [ ] **Step 4: Implement the adapter**

```python path=src/dllm_planners/models/fast_dllm_v2.py
"""Fast-dLLM v2 adapter (block diffusion), use_block_cache=False only.

Primitives mirror Fast_dLLM_QwenForCausalLM.generate() [sourced: modeling.py of
Efficient-Large-Model/Fast_dLLM_v2_1.5B at revision 25093b6f63300adfd57f72145083c8a528fe4f16,
L653-822] so that the generic loop reproduces its output under greedy decoding. Details and the
line-by-line mapping are in docs/plans/2026-10-19-harness-core.md (Task 8).

The softmax runs in the model dtype by default (what the official code does); pass
`softmax_dtype=torch.float32` for a production run that does not need bit parity.
"""

from __future__ import annotations

from typing import Any

import torch

from dllm_planners.decoding.types import (
    REASON_COMMIT_ARGMAX,
    REASON_PREFILL_ARGMAX,
    Commit,
    DecodeState,
    Forced,
    ForwardCost,
    ModelSpec,
    Prefill,
    StepView,
    Window,
)

BLOCK = 32
MASK_TOKEN = "|<MASK>|"
STOP_TOKEN = "<|im_end|>"
STOP_TOKEN_ID = 151645


class FastDLLMv2Adapter:
    def __init__(
        self,
        model: Any,
        *,
        mask_id: int = 151665,
        stop_id: int = STOP_TOKEN_ID,
        softmax_dtype: torch.dtype | None = None,
        top_k: int = 5,
        exclude_mask_logit: bool = False,
    ) -> None:
        self.model = model
        self.softmax_dtype = softmax_dtype
        self.top_k = top_k
        self.exclude_mask_logit = exclude_mask_logit
        self.spec = ModelSpec(
            name="fast-dllm-v2",
            mask_id=mask_id,
            stop_ids=(stop_id,),
            native_block=BLOCK,
            logit_shift=True,
        )

    @staticmethod
    def _cache_len(cache: Any) -> int:
        return 0 if cache is None else int(cache.get_seq_length())

    def _probs(self, logits: torch.Tensor) -> torch.Tensor:
        if self.exclude_mask_logit:
            logits = logits.clone()
            logits[..., self.spec.mask_id] = float("-inf")
        if self.softmax_dtype is not None:
            logits = logits.to(self.softmax_dtype)
        return torch.softmax(logits, dim=-1)

    def _forced(self, last_logits: torch.Tensor, pos: int, reason: str) -> Forced:
        """argmax of the last logit (no shift, no threshold) [sourced: modeling.py L698, L745]."""
        logits = last_logits[0]
        if self.exclude_mask_logit:
            logits = logits.clone()
            logits[self.spec.mask_id] = float("-inf")
        tok = int(torch.argmax(logits))
        conf = float(torch.softmax(logits.float(), dim=-1)[tok])
        return Forced(pos=pos, token=tok, conf=conf, reason=reason)

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        n = int(prompt_ids.numel())
        if n <= BLOCK:  # modeling.py L684: no prefill for short prompts, cache stays None
            return Prefill(cache=None, cost=None)
        usable = n // BLOCK * BLOCK
        out = self.model(
            input_ids=prompt_ids[:usable].unsqueeze(0),
            use_cache=True,
            update_past_key_values=True,
            block_size=BLOCK,
        )
        forced: tuple[Forced, ...] = ()
        if n % BLOCK == 0:  # modeling.py L698-699
            forced = (self._forced(out.logits[:, -1], n, REASON_PREFILL_ARGMAX),)
        return Prefill(
            cache=out.past_key_values, cost=ForwardCost(usable, usable, usable), forced=forced
        )

    @torch.no_grad()
    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        block_ids = state.tokens[window.block_start : window.block_end].unsqueeze(0)
        out = self.model(
            input_ids=block_ids,
            use_cache=True,
            past_key_values=state.cache,
            update_past_key_values=False,
        )
        logits = torch.cat([out.logits[:, :1, :], out.logits[:, :-1, :]], dim=1)  # L795
        lo = window.start - window.block_start
        hi = window.end - window.block_start
        probs = self._probs(logits[:, lo:hi])  # sliced first, then softmax (L798, L839-841)
        x1 = probs.argmax(dim=-1)
        x1_p = torch.gather(probs, -1, x1.unsqueeze(-1)).squeeze(-1)
        cand = torch.nonzero(state.tokens[window.start : window.end] == self.spec.mask_id)
        cand = cand.flatten()
        cand_probs = probs[0, cand].float()
        top_p, top_ids = torch.topk(cand_probs, min(self.top_k, cand_probs.shape[-1]), dim=-1)
        entropy = -(cand_probs * torch.log(cand_probs.clamp_min(1e-30))).sum(dim=-1)
        q = int(block_ids.shape[1])
        return StepView(
            pos=cand + window.start,
            tok=x1[0, cand],
            conf=x1_p[0, cand],
            entropy=entropy,
            top_ids=top_ids,
            top_p=top_p,
            cost=ForwardCost(q, self._cache_len(state.cache) + q, q),
        )

    @torch.no_grad()
    def after_window(self, state: DecodeState, window: Window) -> Commit | None:
        block_ids = state.tokens[window.block_start : window.block_end].unsqueeze(0)
        n_ctx_before = self._cache_len(state.cache)
        out = self.model(
            input_ids=block_ids,
            use_cache=True,
            past_key_values=state.cache,
            update_past_key_values=True,
            block_size=BLOCK,
        )
        forced = self._forced(out.logits[:, -1], window.block_end, REASON_COMMIT_ARGMAX)
        q = int(block_ids.shape[1])
        return Commit(
            cache=out.past_key_values,
            cost=ForwardCost(q, n_ctx_before + q, q),
            forced=(forced,),
        )


def load_fast_dllm_v2(
    entry: dict[str, Any],
    dtype: torch.dtype,
    *,
    device: str = "cuda",
    **adapter_kwargs: Any,
) -> tuple[FastDLLMv2Adapter, Any]:
    """Load tokenizer and weights pinned by the registry entry and wrap them in the adapter.

    Verifies the mask and stop ids against the tokenizer instead of assuming them. `dtype` is
    chosen by the caller (the registry's `default_dtype: auto` is resolved in scripts/run.py)."""
    import transformers

    common = {"revision": entry["revision"], "trust_remote_code": entry["trust_remote_code"]}
    tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **common)
    mask_id = entry["mask_token_id"]
    if tokenizer.convert_ids_to_tokens(mask_id) != MASK_TOKEN:
        raise ValueError(f"id {mask_id} is not {MASK_TOKEN!r} in this tokenizer")
    if tokenizer.convert_tokens_to_ids(STOP_TOKEN) != STOP_TOKEN_ID:
        raise ValueError(f"{STOP_TOKEN!r} is not id {STOP_TOKEN_ID} in this tokenizer")
    loader = getattr(transformers, entry["loader"])
    model = loader.from_pretrained(entry["hf_id"], dtype=dtype, **common).to(device).eval()
    return FastDLLMv2Adapter(model, mask_id=mask_id, **adapter_kwargs), tokenizer
```

- [ ] **Step 5: Run the oracle tests**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/oracle/test_fast_dllm_v2_stub.py -v`
Expected: all passed (96 fp32 cases, 12 fp16 cases, plus the 5 others), no skips. If an oracle comparison fails, do NOT edit `tests/support/official_v2.py`. Diagnose with `superpowers:systematic-debugging`: print the first index where the ids differ and the call counts of both sides. Likely culprits: block alignment arithmetic, the cache threading (`None` until a forward returns one), the logit shift, or the stop rule slices (see the stop-rule table).

- [ ] **Step 6: Gate**

Run: `cd /c/dev/dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`
Expected: clean and green.

- [ ] **Step 7: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/models/fast_dllm_v2.py tests/support/official_v2.py tests/support/stub_v2_model.py tests/oracle/test_fast_dllm_v2_stub.py && git commit -m "feat: add Fast-dLLM v2 adapter with a CPU oracle test against the official loop"
```

---

### Task 9: Runner and `scripts/run.py`

**Files:**
- Create: `src/dllm_planners/runner.py`, `scripts/run.py`
- Modify: `scripts/README.md` (run layout section), `README.md` (status line), `ARCHITECTURE.md` (banner line), the five package `__init__.py` docstrings
- Test: `tests/integration/test_runner.py`

- [ ] **Step 1: Write the failing tests**

```python path=tests/integration/test_runner.py
import pytest

from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.runner import run_and_write
from dllm_planners.trace.io import read_manifest, read_result, read_steps
from dllm_planners.trace.manifest import SCHEMA_VERSION
from tests.support.helpers import make_prompt

RUN_ID = "20261019-000000-test"


def run(tmp_path):
    fake = FakeAdapter(blocks=True, stop_ids=(30,), overrides={50: 30})
    return run_and_write(
        adapter=fake,
        tokenizer=FakeTokenizer(),
        planner=build_planner("top-k", k=2),
        windows=AbsoluteAlignedBlocks(),
        stop=StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id),
        prompt_ids=make_prompt(40),
        prompt_text="prompt",
        max_new_tokens=64,
        manifest={"schema_version": SCHEMA_VERSION, "run_id": RUN_ID},
        runs_root=tmp_path,
    )


def test_run_and_write_creates_the_documented_layout(tmp_path):
    run_dir, result = run(tmp_path)
    assert run_dir == tmp_path / RUN_ID
    sample_dir = run_dir / "samples" / "s0"
    assert read_manifest(run_dir)["run_id"] == RUN_ID
    assert len(read_steps(sample_dir)) == len(result.steps)
    assert read_result(sample_dir)["totals"]["nfe_total"] == result.counters.nfe_total


def test_a_second_run_with_the_same_id_is_refused(tmp_path):
    run(tmp_path)
    with pytest.raises(FileExistsError):
        run(tmp_path)
```

- [ ] **Step 2: Run to verify failure**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/integration/test_runner.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'dllm_planners.runner'`.

- [ ] **Step 3: Implement the runner**

```python path=src/dllm_planners/runner.py
"""Decode one sample and write its run directory: manifest.json, steps.jsonl, result.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.protocols import ModelAdapter, Planner, WindowPolicy
from dllm_planners.decoding.records import DecodeResult
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.trace.io import write_manifest, write_sample
from dllm_planners.trace.sample import TokenizerLike, build_result


def run_and_write(
    *,
    adapter: ModelAdapter,
    tokenizer: TokenizerLike,
    planner: Planner,
    windows: WindowPolicy,
    stop: StopPolicy,
    prompt_ids: torch.Tensor,
    prompt_text: str,
    max_new_tokens: int,
    manifest: dict[str, Any],
    runs_root: Path,
    sample_id: str = "s0",
) -> tuple[Path, DecodeResult]:
    result = decode(adapter, planner, windows, stop, prompt_ids, max_new_tokens)
    sample = build_result(
        result,
        tokenizer=tokenizer,
        sample_id=sample_id,
        prompt_text=prompt_text,
        special_ids=frozenset(adapter.spec.stop_ids),
    )
    run_dir = Path(runs_root) / manifest["run_id"]
    write_manifest(run_dir, manifest)
    write_sample(run_dir, sample_id, result.steps, sample)
    return run_dir, result
```

- [ ] **Step 4: Run the runner tests**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/integration/test_runner.py -v`
Expected: 2 passed.

- [ ] **Step 5: Write the CLI**

```python path=scripts/run.py
"""Decode one prompt with a registry model and write a trace run directory (runs/<run_id>/).

Usage:
    uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat \
        --planner threshold --tau 0.9 --max-new-tokens 128
"""

import argparse
import random
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before torch/transformers read HF_HOME

import torch  # noqa: E402

from dllm_planners.decoding.planners.planner import build_planner  # noqa: E402
from dllm_planners.decoding.stop import StopPolicy  # noqa: E402
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks  # noqa: E402
from dllm_planners.models.fast_dllm_v2 import load_fast_dllm_v2  # noqa: E402
from dllm_planners.models.registry import get_entry, load_registry  # noqa: E402
from dllm_planners.runner import run_and_write  # noqa: E402
from dllm_planners.trace.manifest import build_manifest, make_run_id  # noqa: E402

ADAPTERS = {"fast-dllm-v2-1.5b": load_fast_dllm_v2}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
BF16_MIN_COMPUTE_MAJOR = 8  # Ampere or newer; Turing has no native bf16
BLOCK_SIZE = 32
WINDOW_SIZE = 8


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(load_registry()))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="prompt text")
    source.add_argument("--prompt-file", type=Path, help="UTF-8 file with the prompt text")
    parser.add_argument("--planner", choices=["threshold", "topk"], default="threshold")
    parser.add_argument("--tau", type=float, help="threshold: strict > tau (plus the best token)")
    parser.add_argument("--k", type=int, help="top-k: tokens per step")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    return parser


def resolve_dtype(name: str) -> torch.dtype:
    if name != "auto":
        return DTYPES[name]
    major, _minor = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16


def encode_prompt(tokenizer, text: str, chat: bool) -> torch.Tensor:
    if chat:
        messages = [{"role": "user", "content": text}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return ids.to("cuda")


def make_manifest(args, entry, adapter, tokenizer, planner, ids) -> dict:
    param = args.tau if args.planner == "threshold" else args.k
    return build_manifest(
        run_id=make_run_id(f"{args.model}-{args.planner}-{param}"),
        model_key=args.model,
        model_entry=entry,
        spec=adapter.spec,
        vocab_size=adapter.model.config.vocab_size,
        mask_token=tokenizer.convert_ids_to_tokens(adapter.spec.mask_id),
        dtype={
            "requested": args.dtype,
            "effective": str(next(adapter.model.parameters()).dtype),
            "softmax_dtype": "native",
            "attn_impl": getattr(adapter.model.config, "_attn_implementation", None),
        },
        regime={
            "block_size": BLOCK_SIZE,
            "window_size": WINDOW_SIZE,
            "cache_mode": "prefix-only (use_block_cache=False)",
            "steps": None,
            "max_new_tokens": args.max_new_tokens,
            "stop_policy": "stop token once nothing before it is masked (v2 official)",
        },
        planner=planner.describe(),
        sampling={"temperature": 0, "top_p": None, "seed": args.seed},
        dataset={"name": "cli", "split": None, "n": 1, "prompt_ids": [ids.tolist()]},
    )


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    adapter_loader = ADAPTERS.get(args.model)
    if adapter_loader is None:
        parser.error(f"no adapter for {args.model} yet (available: {', '.join(ADAPTERS)})")
    try:
        planner = build_planner(args.planner, tau=args.tau, k=args.k)
    except ValueError as err:
        parser.error(str(err))
    prompt_text = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    random.seed(args.seed)  # numpy is not a direct dependency; decoding is greedy (no RNG used)
    torch.manual_seed(args.seed)

    entry = get_entry(args.model)
    adapter, tokenizer = adapter_loader(entry, resolve_dtype(args.dtype))
    ids = encode_prompt(tokenizer, prompt_text, args.chat)
    run_dir, result = run_and_write(
        adapter=adapter,
        tokenizer=tokenizer,
        planner=planner,
        windows=AbsoluteAlignedBlocks(BLOCK_SIZE, WINDOW_SIZE),
        stop=StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id),
        prompt_ids=ids,
        prompt_text=prompt_text,
        max_new_tokens=args.max_new_tokens,
        manifest=make_manifest(args, entry, adapter, tokenizer, planner, ids),
        runs_root=args.runs_dir,
    )
    generated = list(result.output_ids[result.prompt_len :])
    print(f"run dir: {run_dir}")
    print(f"prompt tokens: {result.prompt_len}, generated: {result.n_generated}")
    print(f"NFE by role: {result.counters.nfe_by_role}, wall: {result.wall_s:.2f} s")
    print(f"stopped by: {result.stopped_by}")
    print(tokenizer.decode(generated, clean_up_tokenization_spaces=False))


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Update the docs and package docstrings**

Replace the docstring of each package `__init__.py` (these files contain only a docstring today):

`src/dllm_planners/decoding/__init__.py`:
```python
"""Decoding: core types, the single decode loop, window and stop policies.

`loop.decode` owns every adapter forward call and the NFE counters. Planners live in
`decoding.planners` and never call the model. Snapshot/restore for counterfactual branching is
planned, not implemented.
"""
```

`src/dllm_planners/decoding/planners/__init__.py`:
```python
"""Pure planners: a grouping rule followed by a count rule (names per ADR-0001, provisional).

Implemented: count rules `top-k` and `threshold`, grouping rule `co-reveal`. Planned: `factor`,
`one-per-word`, `word-serial`, `word-gated`, `random-paced`.
"""
```

`src/dllm_planners/models/__init__.py`:
```python
"""Model adapters and the registry reader.

Implemented: Fast-dLLM v2 (`use_block_cache=False`). Planned: Qwen3-mdlm, LLaDA, Dream. `fake`
holds CPU test doubles, not a model.
"""
```

`src/dllm_planners/tokenization/__init__.py`:
```python
"""Tokenizer utilities: `WordMap` (token-to-word mapping; the word definition is provisional).

Planned: fertility measurement and Spanish/English word segmentation.
"""
```

`src/dllm_planners/trace/__init__.py`:
```python
"""Trace v0 (schema_version "trace/0"): manifest, result.json and steps.jsonl writers/readers.

One level only (always full). Layout: runs/<run_id>/manifest.json and
runs/<run_id>/samples/<sample_id>/{steps.jsonl,result.json}.
"""
```

In `ARCHITECTURE.md`, replace the first blockquote line (`> **Planned design. Nothing implemented yet.** ...`) with:

```
> **Status:** the harness core is implemented (single decode loop, adapter protocol, `top-k` and `threshold` count rules with the `co-reveal` grouping rule, trace v0, Fast-dLLM v2 adapter without block cache, `scripts/run.py`). Everything else below (other adapters, other grouping rules, snapshot/restore, cache modes, metrics, analysis) is still planned intent. Design note: `vault/10-research/investigations/2026-10-19-harness-design.md`; plan: `docs/plans/2026-10-19-harness-core.md`.
```

In `README.md`, replace `Status: scaffold only; the decoding harness is not built yet.` with `Status: harness core implemented (decode loop, Fast-dLLM v2 adapter, trace v0, scripts/run.py); other models, planners and metrics are planned.`

In `scripts/README.md`, add after item 4 of "Local setup" this new item:

````markdown
5. Decode one prompt and write a trace (loads weights on the GPU):

   ```
   uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat --planner threshold --tau 0.9 --max-new-tokens 64
   ```
````

and replace the whole "Run layout" section (heading plus its code block) with:

````markdown
## Run layout (gitignored `runs/`)

```
runs/<run_id>/
├── manifest.json                  # schema trace/0: git SHA + dirty, model revision, dtype, planner, versions
└── samples/<sample_id>/
    ├── steps.jsonl                # one line per forward (prefill, decode, commit)
    └── result.json                # per-token table (reveal forward, confidence, word ids) and totals
```
````

(Keep the sentence "Only small aggregates derived from runs are committed, under `results/`." that follows.)

- [ ] **Step 7: Gate**

Run: `cd /c/dev/dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`
Expected: clean and green. `scripts/run.py` is only linted here (it needs CUDA and weights to run).

Also run (no GPU needed, argparse only): `cd /c/dev/dllm-planners && uv run python scripts/run.py --help`
Expected: usage text listing `--model {fast-dllm-v2-1.5b,qwen3-0.6b-mdlm}`, `--prompt`, `--prompt-file`, `--planner {threshold,topk}`, `--tau`, `--k`, `--dtype`, `--max-new-tokens`, `--chat`, `--seed`, `--runs-dir`, exit code 0. (This imports torch and transformers but loads no model.)

- [ ] **Step 8: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/runner.py scripts/run.py tests/integration/test_runner.py scripts/README.md README.md ARCHITECTURE.md src/dllm_planners/decoding/__init__.py src/dllm_planners/decoding/planners/__init__.py src/dllm_planners/models/__init__.py src/dllm_planners/tokenization/__init__.py src/dllm_planners/trace/__init__.py && git commit -m "feat: add run_and_write and scripts/run.py; update docs for the implemented harness core"
```

- [ ] **Step 9: HUMAN RUNS THIS (Ciro): run.py smoke on the GPU**

The executing agent must STOP here and ask. Do not run this. It loads Fast-dLLM v2 weights.

```bash
cd /c/dev/dllm-planners && uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Escribe una frase corta sobre Buenos Aires." --chat --planner threshold --tau 0.9 --max-new-tokens 64
```

Expected: prints `run dir: ...\runs\<run_id>`, NFE by role with `prefill`, `decode` and `commit` entries, `stopped by`, and Spanish text. Then validate the files (replace `<run_id>`):

```bash
cd /c/dev/dllm-planners && uv run python -c "import sys; from pathlib import Path; from dllm_planners.trace.io import read_manifest, read_steps, read_result; d = Path(sys.argv[1]); print(read_manifest(d)['model']['revision']); s = d / 'samples' / 's0'; print(len(read_steps(s)), read_result(s)['totals'])" runs/<run_id>
```

Expected: the pinned revision `25093b6f63300adfd57f72145083c8a528fe4f16`, the number of forwards, and the totals dict.

---

### Task 10: GPU parity test (written by the agent, RUN by Ciro) and final checks

**Files:**
- Create: `tests/gpu/test_parity_gpu.py`

The test compares, on real weights, the harness output ids with `model.generate(...)` (greedy, `use_block_cache=False`, `small_block_size=8`, `block_size=32`) and the harness NFE (prefill + decode + commit) with the number of `model.forward` calls the official run makes (the instance's `forward` is wrapped, restored in `finally`). Prompt lengths are chosen to hit the three prefill cases: `<= 32` (no prefill), `> 32` and not a multiple of 32, and an exact multiple (64, which forces a token after the prompt); `32` itself covers the quirk where no prefill runs and the prompt is not seen by the first block. Thresholds 1.0 and 0.5.

- [ ] **Step 1: Write the test file**

```python path=tests/gpu/test_parity_gpu.py
"""Parity of the harness with the official Fast-dLLM v2 generate() on real weights.

HUMAN RUNS THIS (Ciro): uv run pytest -m gpu tests/gpu/test_parity_gpu.py -v -s -rs
Skipped without CUDA or without the pinned snapshot in the local HF cache.
"""

from contextlib import contextmanager

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fast_dllm_v2 import load_fast_dllm_v2
from dllm_planners.models.registry import get_entry

pytestmark = pytest.mark.gpu

ENTRY = get_entry("fast-dllm-v2-1.5b")
BF16_MIN_COMPUTE_MAJOR = 8
SPANISH_SENTENCE = "La capital de Argentina es Buenos Aires y su río es el Río de la Plata. "


def chat_ids(tok, text):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    return tok(rendered, add_special_tokens=False, return_tensors="pt").input_ids[0]


def raw_ids(tok, n):
    ids = tok(SPANISH_SENTENCE * 10, add_special_tokens=False, return_tensors="pt").input_ids[0]
    assert len(ids) >= n
    return ids[:n]


# name -> (prompt builder, max_new_tokens)
CASES = {
    "chat-es-short": (lambda t: chat_ids(t, "Hola, ¿cómo estás?"), 64),
    "chat-es-medium": (
        lambda t: chat_ids(t, "Explicá en tres frases qué es una red neuronal."),
        96,
    ),
    "chat-en-long": (lambda t: chat_ids(t, "Write a very long story about a dragon."), 64),
    "raw-20": (lambda t: raw_ids(t, 20), 64),  # <= 32: no prefill
    "raw-32": (lambda t: raw_ids(t, 32), 64),  # == 32: no prefill, prompt unseen by block 1
    "raw-40": (lambda t: raw_ids(t, 40), 64),  # > 32, not a multiple: prefill, no forced token
    "raw-64": (lambda t: raw_ids(t, 64), 64),  # multiple of 32: prefill plus forced token
}


def snapshot_present() -> bool:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(ENTRY["hf_id"], revision=ENTRY["revision"], local_files_only=True)
    except Exception:  # any failure means "not usable locally"
        return False
    return True


@pytest.fixture(scope="module")
def loaded():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if not snapshot_present():
        pytest.skip("Fast-dLLM v2 snapshot not in the local HF cache")
    major, _minor = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16
    return load_fast_dllm_v2(ENTRY, dtype)


@contextmanager
def count_forward(model):
    """Count calls of model.forward by wrapping it on the instance; always restored."""
    original = model.forward
    counter = {"calls": 0}

    def wrapped(*args, **kwargs):
        counter["calls"] += 1
        return original(*args, **kwargs)

    model.forward = wrapped
    try:
        yield counter
    finally:
        del model.forward  # drop the instance attribute; the class method is used again


def test_prompt_length_cases_cover_the_prefill_branches(loaded):
    _, tok = loaded
    assert len(CASES["raw-20"][0](tok)) == 20
    assert len(CASES["raw-32"][0](tok)) == 32
    n40, n64 = len(CASES["raw-40"][0](tok)), len(CASES["raw-64"][0](tok))
    assert n40 > 32 and n40 % 32 != 0
    assert n64 > 32 and n64 % 32 == 0


@pytest.mark.parametrize("tau", [1.0, 0.5])
@pytest.mark.parametrize("name", list(CASES))
def test_harness_matches_official_generate(loaded, name, tau):
    adapter, tok = loaded
    model = adapter.model
    build, max_new = CASES[name]
    ids = build(tok).to("cuda")
    with count_forward(model) as official_count:
        official = model.generate(
            ids.unsqueeze(0), tokenizer=tok, max_new_tokens=max_new, threshold=tau
        )
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id)
    with count_forward(model) as harness_count:
        result = decode(
            adapter,
            build_planner("threshold", tau=tau),
            AbsoluteAlignedBlocks(),
            stop,
            ids,
            max_new,
        )
    print(
        f"\n{name} tau={tau}: n_prompt={len(ids)} generated={result.n_generated} "
        f"stopped_by={result.stopped_by} nfe={result.counters.nfe_by_role} "
        f"official_forward_calls={official_count['calls']}"
    )
    expected = official[0].tolist()
    if list(result.output_ids) != expected:
        first = next(
            (
                i
                for i, (a, b) in enumerate(zip(result.output_ids, expected, strict=False))
                if a != b
            ),
            min(len(expected), len(result.output_ids)),
        )
        pytest.fail(
            f"ids differ at index {first} (n_prompt={len(ids)}): "
            f"harness={list(result.output_ids)[max(first - 2, 0) : first + 3]} "
            f"official={expected[max(first - 2, 0) : first + 3]}"
        )
    assert result.counters.nfe_total == official_count["calls"] == harness_count["calls"]
```

- [ ] **Step 2: Verify it is collected but deselected by default (no GPU needed)**

Run: `cd /c/dev/dllm-planners && uv run pytest tests/gpu/test_parity_gpu.py -v`
Expected: `no tests ran` with all tests deselected and exit code 5 (the default `-m "not gpu"` excludes the module; exit code 5 is expected here). This only imports the module; it does not load weights.

Run: `cd /c/dev/dllm-planners && uv run pytest --collect-only -m gpu tests/gpu/test_parity_gpu.py -q`
Expected: lists 15 tests (1 length test + 7 cases x 2 thresholds). Collection must not load a model (the fixture is lazy).

- [ ] **Step 3: Full gate**

Run: `cd /c/dev/dllm-planners && uv run ruff format . && uv run ruff check . && uv run pytest`
Expected: clean and green, no gpu tests run.

- [ ] **Step 4: Commit**

```bash
cd /c/dev/dllm-planners && git add tests/gpu/test_parity_gpu.py && git commit -m "test: add GPU parity test against the official Fast-dLLM v2 generate (human-run)"
```

- [ ] **Step 5: HUMAN RUNS THIS (Ciro): GPU parity**

The executing agent must STOP here, report that Tasks 1-10 are committed, and ask Ciro to run this. Do not run it. It loads the 1.5B weights on the shared GPU.

```bash
cd /c/dev/dllm-planners && uv run pytest -m gpu tests/gpu/test_parity_gpu.py -v -s -rs
```

Expected: 15 passed. The `-s` output prints one line per case: `n_prompt`, number generated, `stopped_by`, NFE by role, official forward calls. Check that the printed table covers at least one `stopped_by=stop_token` and one `stopped_by=length`; if it does not, add prompts that do (a short chat prompt for stop, a long-story prompt for length) and say so in the PR.

If a case fails: the failure message shows the first differing index and the surrounding ids. Do not weaken the test. Investigate with `superpowers:systematic-debugging`. Most likely suspects, in order: a different tensor shape fed to a forward (SDPA may pick another kernel and flip a near-tie), a wrong cache threading, the stop-rule slices.

- [ ] **Step 6: After the human runs pass, finalize the branch (lead decides)**

One PR for the whole branch (this plan is a new subsystem and a shared contract: planner interface, trace schema, model registry use, so `AGENTS.md` asks for one human review). PR checklist for the description (no "Generated with" line, no AI co-author):

- Link the design note `vault/10-research/investigations/2026-10-19-harness-design.md` and this plan.
- State what was measured (GPU parity: n prompts, dtype, GPU, from Ciro's run) and what was only derived (canvas length formula, stop-rule table: read from `modeling.py`, validated against the transcribed oracle on a stub model and on real weights only for the listed prompts).
- Flag unreviewed conclusions: provisional word definition, `rank` and `reveal_group` interpretations, `forced:prefill_argmax` reason string, `trace_level: 2`.
- Vault follow-ups (Spanish, done by a human or the `session-wrapup` skill): session log, open questions "what is a word", "does top-k with a restrictive grouping fill with other units".

---

## Open questions for the lead

1. **Prefill forced-token reason.** The brief defines `forced:commit_argmax` for the commit forward. The prefill forced token (when `len % 32 == 0`, `len > 32`) is also an argmax outside the planner; this plan records it as `forced:prefill_argmax`. Confirm or rename.
2. **`rank` definition.** Plan: rank of the token's confidence among that step's candidates (0 = best; forced = 0). Alternative: rank of the chosen token in its own position's vocabulary distribution (always 0 under greedy). Which does the viewer want?
3. **Early-stop semantics in `result.json`.** Positions after the first stop token are not part of `tokens` (output is truncated like the official code), but forwards that revealed them still count in NFE and appear in `steps.jsonl`. OK?
4. **Canvas grows per block** (official behaviour) rather than being preallocated in `start()` as in the design note sketch. Chosen for faithfulness; say if you want preallocation.
5. **`count rule k` with multi-position units** counts units, not positions. Only matters once grouping rules other than `co-reveal` exist.
6. **`--dtype auto`** was added to `run.py` (bf16 only on compute capability >= 8, else fp16) because the 2060 has no native bf16. The brief listed only `fp16|bf16`.

## Self-review (done while writing)

- **Spec coverage:** (1) types and protocols: Task 1, module layout in the file-structure section; (2) planners: Task 2; (3) loop, counters, windows, `after_window`, stop: Tasks 3-5; (4) fake adapter and the five required tests: Tasks 4-5 (`test_loop_full.py`, `test_loop_blocks.py`, `test_planners.py` for contract and identity); (5) trace v0 and round trip: Task 7; (6) WordMap with pure and real-tokenizer tests: Task 6; (7) v2 adapter, parity test, `gpu` marker and default exclusion: Tasks 1, 8, 10; (8) `scripts/run.py`: Task 9. "Not in this plan" is listed in Scope.
- **Placeholders:** none; every step has complete code or an exact command. The only deliberate variable is the `<run_id>` printed by the human smoke run.
- **Type consistency:** `StepView`, `Selection`, `Units`, `Choice`, `Forced`, `Prefill`, `Commit`, `Window`, `ForwardCost`, `Counters`, `StepRecord`, `DecodeResult` are defined once (Tasks 1 and 4) and used with the same field names in Tasks 2-10; adapter method names are `prefill`, `forward_window`, `after_window` everywhere; `build_planner(count, grouping, *, tau, k)` is the only planner factory.
- **Not run:** nothing in this plan was executed by its author (no tests, no model). Test expectations marked "hand derivation" were derived from the official code by reading; the executing agent runs them.
