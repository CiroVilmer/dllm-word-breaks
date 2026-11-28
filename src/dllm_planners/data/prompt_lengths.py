"""Prompt lengths of a dataset per model, with the chat template applied, against its context.

Tokenizer only (no weights). The ids come from `runs.config.prompt_encoder`, the route `run` and
`bench.py plan --check-prompts` use, so an AR model with prompt source `dllm-ids` counts exactly
its paired dLLM's ids. `bench.plan.prompt_problems` checks the cells of one spec against the
models that have a `check_context` (today Dream only); this module reports the distribution and
the overflows for any model with a known limit, before any spec exists.

The limits are `04-benchmarks.md` §1 (input + output): Dream's README (2048), LLaDA's
`max_sequence_length` (4096), Llama-3's model card (8192), Qwen2.5 / Fast-dLLM v2 `config.json`
(32768). The caps are the decided `max_new_tokens` per benchmark (04 §2, §8).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from dllm_planners.data.schema import DatasetItem
from dllm_planners.models import dream

CONTEXT_LIMITS = {
    "fast-dllm-v2-7b": 32768,
    "dream-7b-instruct": dream.MAX_CONTEXT,
    "llada-8b-instruct": 4096,
    "qwen2.5-7b-instruct-ar": 32768,
    "llama-3-8b-instruct-ar": 8192,
}
CAPS = {
    "mgsm-cot-0shot": 512,
    "mgsm-cot-8shot": 512,
    "mgsm11-cot-0shot": 512,
    "mmluprox-lite-cot-0shot": 512,
    "ifeval": 1280,
    "flores-plus-devtest": 128,
}
# IFEval is not run on the full-canvas models (04 decision A)
NOT_RUN = {("ifeval", "llada-8b-instruct"), ("ifeval", "dream-7b-instruct")}


@dataclass(frozen=True)
class LengthStats:
    lang: str
    n: int
    median: float
    p95: float
    max: int
    over: tuple[str, ...]  # ids whose prompt + cap exceeds the context


def percentile(values: Sequence[int], q: float) -> float:
    """Linear-interpolation percentile (numpy's default), `q` in [0, 100]."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    pos = (len(ordered) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def length_stats(
    items: Sequence[DatasetItem],
    count: Callable[[DatasetItem], int],
    cap: int,
    context: int,
) -> list[LengthStats]:
    """One row per language (sorted): prompt token counts and the items over `context`."""
    by_lang: dict[str, list[tuple[str, int]]] = {}
    for item in items:
        by_lang.setdefault(item.lang, []).append((item.id, count(item)))
    rows = []
    for lang in sorted(by_lang):
        counts = [n for _, n in by_lang[lang]]
        rows.append(
            LengthStats(
                lang=lang,
                n=len(counts),
                median=percentile(counts, 50),
                p95=percentile(counts, 95),
                max=max(counts),
                over=tuple(sorted(i for i, n in by_lang[lang] if n + cap > context)),
            )
        )
    return rows


def model_counter(model_key: str, pairs_with: str | None = None) -> Callable[[DatasetItem], int]:
    """Prompt token count of an item for `model_key` (chat template from the item's flag)."""
    from dllm_planners.models.registry import get_entry
    from dllm_planners.runs import RunConfig
    from dllm_planners.runs.config import default_tokenizer_loader, prompt_encoder

    cfg = RunConfig(model=model_key, pairs_with=pairs_with)
    tokenizer = default_tokenizer_loader(model_key, get_entry(model_key))
    encode = prompt_encoder(cfg, tokenizer, "cpu", default_tokenizer_loader)
    return lambda item: int(encode(item.text, item.chat).numel())
