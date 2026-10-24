"""Interfaces between the loop, adapters, planners and window policies.

Invariants (ARCHITECTURE.md): only the loop calls an adapter; planners never see the adapter;
`Planner.select` is pure and returns a subset of the candidate positions, empty only for count
rules that declare `allows_empty_steps` (the forward still counts).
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
