"""AR quality outputs from HF `generate` (engine `hf-generate`), replayed through our decode loop.

`generate_batch` runs one static, left-padded batch with the harness `GenerationConfig` and
`use_model_defaults=False` (models/ar.py), with a passive `StepRecorder` logits processor that
keeps, per step and row, what the trace needs (probability of the generated token, entropy,
top-k). Each row is cut at the first stop id of the cell (by position: pad ids after a finished
row are never read, even when the pad id is itself a stop id or a content token) and returned as
a `RowRecord`.

`ReplayARAdapter` serves one `RowRecord` to the single decode loop (`decoding.loop.decode`) with
the AR window, count rule and stop policy, so the trace (`steps.jsonl`, `result.json`), the NFE
count, the stop cut and `stopped_by` come from the same code as the loop engine. It never calls a
model: the real forwards are `generate`'s; the loop counts and records them as replayed. The same
replay, with a larger stop set, derives one pair's output from another's (bench/derive.py).

Research note: vault/10-research/investigations/2026-11-02-ar-generate-quality-path.md.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import transformers

from dllm_planners.decoding.types import (
    REASON_PREFILL_ARGMAX,
    DecodeState,
    Forced,
    ForwardCost,
    ModelSpec,
    Prefill,
    StepView,
    Window,
)
from dllm_planners.models.ar import harness_generation_config
from dllm_planners.speed.batching import left_pad

DEFAULT_TOP_K = 5  # the ARAdapter default: the same top-k the loop engine records


@dataclass(frozen=True)
class RowRecord:
    """One generated row, cut after the first stop id of the cell (inclusive) or at the cap.

    `conf[j]` is the probability (softmax in fp32 of the logits `generate` decided on) of
    `tokens[j]`; `entropy`, `top_ids`, `top_p` describe the same distribution."""

    prompt_len: int
    tokens: tuple[int, ...]
    conf: tuple[float, ...]
    entropy: tuple[float, ...]
    top_ids: tuple[tuple[int, ...], ...]
    top_p: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        n = len(self.tokens)
        lengths = {len(self.conf), len(self.entropy), len(self.top_ids), len(self.top_p)}
        if lengths != {n}:
            raise ValueError(f"RowRecord fields disagree in length: tokens {n}, others {lengths}")

    def to_json(self) -> dict[str, Any]:
        return {
            "prompt_len": self.prompt_len,
            "tokens": list(self.tokens),
            "conf": list(self.conf),
            "entropy": list(self.entropy),
            "top_ids": [list(r) for r in self.top_ids],
            "top_p": [list(r) for r in self.top_p],
        }


class StepRecorder(transformers.LogitsProcessor):
    """Passive logits processor: returns `scores` unchanged. Per call it computes the fp32
    softmax of the batch's scores and keeps the entropy and top-k; the probability of the token
    generated at a step is read at the next call (from `input_ids[:, -1]`) or, for the last
    step, by `finish(new_ids)`. Only small per-step tensors stay on the device; one host copy at
    the end."""

    def __init__(self, top_k: int = DEFAULT_TOP_K) -> None:
        self.top_k = top_k
        self._prev: torch.Tensor | None = None
        self.conf: list[torch.Tensor] = []
        self.entropy: list[torch.Tensor] = []
        self.top_ids: list[torch.Tensor] = []
        self.top_p: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self._prev is not None:
            self.conf.append(self._prev.gather(-1, input_ids[:, -1:].long())[:, 0])
        probs = torch.softmax(scores.float(), dim=-1)
        top_p, top_ids = torch.topk(probs, min(self.top_k, probs.shape[-1]), dim=-1)
        self.entropy.append(-(probs * torch.log(probs.clamp_min(1e-30))).sum(-1))
        self.top_ids.append(top_ids)
        self.top_p.append(top_p)
        self._prev = probs
        return scores

    def finish(self, new_ids: torch.Tensor) -> dict[str, list]:
        """Host lists per step ([T][B], [T][B][k]) once `generate` returned `new_ids` [B, T]."""
        if self._prev is not None:
            last = new_ids[:, -1:].to(self._prev.device).long()
            self.conf.append(self._prev.gather(-1, last)[:, 0])
            self._prev = None
        if len(self.conf) != new_ids.shape[1]:
            raise RuntimeError(
                f"the recorder saw {len(self.conf)} steps but generate returned "
                f"{new_ids.shape[1]} new tokens: another logits processor or a cache path "
                "skipped it"
            )
        return {
            "conf": torch.stack(self.conf, 1).cpu().tolist(),
            "entropy": torch.stack(self.entropy, 1).cpu().tolist(),
            "top_ids": torch.stack(self.top_ids, 1).cpu().tolist(),
            "top_p": torch.stack(self.top_p, 1).cpu().tolist(),
        }


def hf_generate(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cfg: Any,
    logits_processor: Sequence[Any] | None = None,
) -> torch.Tensor:
    """One batched `generate` under `cfg`; returns only the new ids [B, T]. The shared wrapper of
    the quality and the timing paths. `use_model_defaults=False` is required: transformers 4.57.6
    otherwise lets the repo's generation_config leak in (models/ar.py `generate_greedy`)."""
    device = next(model.parameters()).device
    extra = {}
    if logits_processor:
        extra["logits_processor"] = transformers.LogitsProcessorList(list(logits_processor))
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            generation_config=cfg,
            use_model_defaults=False,
            **extra,
        )
    return out[:, input_ids.shape[1] :]


def cut_length(row: Sequence[int], stop_ids: Sequence[int]) -> int:
    """Tokens kept: up to and including the first stop id, else all (the loop's stop rule)."""
    stops = set(stop_ids)
    for j, tok in enumerate(row):
        if tok in stops:
            return j + 1
    return len(row)


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def generate_batch(
    model: Any,
    prompts: Sequence[torch.Tensor],
    *,
    stop_ids: tuple[int, ...],
    pad_id: int,
    max_new_tokens: int,
    top_k: int = DEFAULT_TOP_K,
    sync: Callable[[], None] = _cuda_sync,
    clock: Callable[[], float] = time.perf_counter,
    generate: Callable[..., torch.Tensor] = hf_generate,
) -> tuple[list[RowRecord], float]:
    """Greedy `generate` of one static batch (left padded), cut per row at the first stop id.
    Returns the rows (in `prompts` order) and the wall clock of the call: one `sync()` before and
    one after, nothing inside. A CUDA OOM propagates (the bench records it per cell)."""
    if not prompts:
        raise ValueError("an empty batch")
    ids, mask = left_pad(prompts, pad_id)
    cfg = harness_generation_config(tuple(stop_ids), pad_id, max_new_tokens)
    recorder = StepRecorder(top_k)
    sync()
    start = clock()
    new_ids = generate(model, ids, mask, cfg, [recorder])
    sync()
    wall = clock() - start
    steps = recorder.finish(new_ids)
    rows = []
    for i, row in enumerate(new_ids.tolist()):
        n = cut_length(row, stop_ids)
        rows.append(
            RowRecord(
                prompt_len=int(prompts[i].numel()),
                tokens=tuple(row[:n]),
                conf=tuple(steps["conf"][i][:n]),
                entropy=tuple(steps["entropy"][i][:n]),
                top_ids=tuple(tuple(r) for r in steps["top_ids"][i][:n]),
                top_p=tuple(tuple(r) for r in steps["top_p"][i][:n]),
            )
        )
    return rows, wall


def row_from_steps(prompt_len: int, steps: Sequence[Mapping[str, Any]]) -> RowRecord:
    """The `RowRecord` a written AR trace (`steps.jsonl` rows, in order) was replayed from: the
    prefill row's forced token and conf, then one decode row per token (its single candidate).
    Used to derive a cell from another pair's run. Token 0's entropy and top-k are not in the
    trace (a prefill row has no candidates) and the replay never reads them: they are filled
    with (entropy 0.0, top-1 = the token itself)."""
    if not steps or steps[0]["role"] != "prefill":
        raise ValueError("an AR trace starts with its prefill row")
    pre = steps[0]
    tok0, conf0 = int(pre["tok"][0]), float(pre["chosen_conf"][0])
    tokens, conf, entropy, top_ids, top_p = [tok0], [conf0], [0.0], [(tok0,)], [(conf0,)]
    for row in steps[1:]:
        if row["role"] != "decode" or len(row["cand"]) != 1:
            raise ValueError(f"forward {row['fwd']} is not a one-candidate AR decode row")
        tokens.append(int(row["tok"][0]))
        conf.append(float(row["conf"][0]))
        entropy.append(float(row["entropy"][0]))
        top_ids.append(tuple(row["top_ids"][0]))
        top_p.append(tuple(row["top_p"][0]))
    return RowRecord(
        prompt_len=prompt_len,
        tokens=tuple(tokens),
        conf=tuple(conf),
        entropy=tuple(entropy),
        top_ids=tuple(top_ids),
        top_p=tuple(top_p),
    )


class ReplayARAdapter:
    """A `ModelAdapter` that serves a generated row to the decode loop and calls no model. The
    costs are those of `ARAdapter` (prefill (P, P, 1); decode (1, slot, 1)), per sequence and
    without the batch's padding. The sentinel mask id is `vocab_size`, as in `ARAdapter`."""

    def __init__(
        self,
        row: RowRecord,
        *,
        name: str,
        stop_ids: tuple[int, ...],
        vocab_size: int,
    ) -> None:
        self.row = row
        self.spec = ModelSpec(
            name=name,
            mask_id=int(vocab_size),
            stop_ids=tuple(stop_ids),
            native_block=None,
            logit_shift=True,
        )

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        n = int(prompt_ids.numel())
        if n != self.row.prompt_len:
            raise ValueError(
                f"prompt has {n} ids but the row was generated from {self.row.prompt_len}"
            )
        if not self.row.tokens:
            raise ValueError("the row has no generated token")
        forced = Forced(
            pos=n,
            token=int(self.row.tokens[0]),
            conf=float(self.row.conf[0]),
            reason=REASON_PREFILL_ARGMAX,
        )
        return Prefill(cache=None, cost=ForwardCost(n, n, 1), forced=(forced,))

    @torch.no_grad()
    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        slot = window.start
        if window.end != slot + 1:
            raise ValueError(f"AR windows hold one slot, got [{window.start}, {window.end})")
        if int(state.tokens[slot - 1]) == self.spec.mask_id:
            raise ValueError(f"slot {slot - 1} still holds the sentinel; it must never be fed")
        j = slot - self.row.prompt_len
        if not 0 < j < len(self.row.tokens):
            raise ValueError(
                f"the loop asks for generated token {j} but the row holds {len(self.row.tokens)} "
                "(it was cut at a stop the loop's stop policy does not have)"
            )
        dev = state.tokens.device
        return StepView(
            pos=torch.tensor([slot], device=dev),
            tok=torch.tensor([self.row.tokens[j]], device=dev),
            conf=torch.tensor([self.row.conf[j]], dtype=torch.float32, device=dev),
            entropy=torch.tensor([self.row.entropy[j]], dtype=torch.float32, device=dev),
            top_ids=torch.tensor([self.row.top_ids[j]], device=dev),
            top_p=torch.tensor([self.row.top_p[j]], dtype=torch.float32, device=dev),
            cost=ForwardCost(1, slot, 1),
        )

    def after_window(self, state: DecodeState, window: Window) -> None:
        return None
