"""The backend that decodes with the harness: `decode_batch()` for Fast-dLLM v2, `decode()` for the
other models. It reuses the bench's calls (`bench/execute.py`: `_run_batched_cell`, `_run_cell`)
and writes nothing: the worker persists what it returns.

The model loads on the first job, never at construction (ADR-0012)."""

from __future__ import annotations

import gc
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from dllm_planners.bench.execute import default_loader, seed_everything
from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.models.registry import get_entry
from dllm_planners.runner import decode_one
from dllm_planners.runs.config import build_planner_for, build_windows_for, make_manifest
from dllm_planners.runs.profiles import (
    BATCHED_FINISHED_ROWS,
    NEMOTRON_KEYS,
    PROFILES,
    chat_kwargs_for,
)
from dllm_planners.serving.store import Generation
from dllm_planners.serving.types import DecodeSettings, GenerationRequest, is_batched_model
from dllm_planners.trace.sample import build_result

Loader = Callable[[], tuple[Any, Any]]


def encode_conversation(
    tokenizer, messages: Sequence[Mapping[str, str]], device, chat_kwargs: Mapping | None = None
) -> torch.Tensor:
    """The prompt ids of a whole conversation: the chat template over every turn, then the same
    tokenizer call as `runs.config.encode_prompt`."""
    text = render_conversation(tokenizer, messages, chat_kwargs)
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return ids.to(device)


def render_conversation(tokenizer, messages, chat_kwargs: Mapping | None = None) -> str:
    return tokenizer.apply_chat_template(
        [dict(m) for m in messages],
        tokenize=False,
        add_generation_prompt=True,
        **(chat_kwargs or {}),
    )


def nemotron_refusal(model_key: str) -> str | None:
    """Why serving refuses a Nemotron key, or None for any other model."""
    if model_key not in NEMOTRON_KEYS:
        return None
    return (
        f"{model_key} cannot be served: the chat server is for Fast-dLLM v2 and Qwen models only "
        "(it caches one adapter, and the Nemotron adapter keeps the first request's "
        "max_new_tokens, which sets where its final block ends). The Nemotron experiment never "
        "serves it; use scripts/bench.py or scripts/run.py"
    )


def _device(adapter) -> torch.device | str:
    return getattr(getattr(adapter, "model", None), "device", "cpu")


class HarnessBackend:
    def __init__(self, model_key: str, *, loader: Loader | None = None) -> None:
        refusal = nemotron_refusal(model_key)
        if refusal is not None:
            raise ValueError(refusal)
        self.model_key = model_key
        self.batched = is_batched_model(model_key)
        self.entry = get_entry(model_key)
        self._loader = loader
        self._loaded: tuple[Any, Any] | None = None
        # True after a release with hold (persona run with --swap-models): the GPU is lent to
        # another model, so a job must not reload this one behind its back (OOM). Only an
        # explicit load gives it back.
        self.held = False

    def _load(self, cfg) -> tuple[Any, Any]:
        if self._loaded is None:
            if self.held:
                raise RuntimeError(
                    "the model was released to free the GPU (a persona run with --swap-models "
                    "is using it): try again when the run ends"
                )
            if self._loader is not None:
                self._loaded = self._loader()
            else:
                self._loaded = default_loader(self.model_key, self.entry, cfg)
        return self._loaded

    @property
    def loaded(self) -> bool:
        return self._loaded is not None

    def load(self, settings: DecodeSettings) -> None:
        """Load now, so the first job of a round does not pay the load (design 2026-12-04)."""
        self.held = False
        self._load(settings.to_run_config(self.model_key, batch_size=1))

    def release(self, hold: bool = True) -> None:
        """Drop the model and give its cached CUDA memory back. With `hold`, jobs fail until the
        next explicit `load` (see `held`); without it, the next job reloads the model."""
        self.held = hold
        self._loaded = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self, requests: Sequence[GenerationRequest]) -> list[Generation]:
        if not requests:
            return []
        settings = requests[0].settings
        if any(r.settings.batch_key() != settings.batch_key() for r in requests):
            raise ValueError("a job must share one settings key (scheduler.next_batch)")
        cfg = settings.to_run_config(self.model_key, batch_size=len(requests))
        adapter, tokenizer = self._load(cfg)
        kwargs = chat_kwargs_for(cfg)
        texts = [render_conversation(tokenizer, r.messages, kwargs) for r in requests]
        device = _device(adapter)
        ids = [encode_conversation(tokenizer, r.messages, device, kwargs) for r in requests]
        if self.batched:
            samples = self._run_batched(cfg, adapter, tokenizer, requests, ids, texts)
        else:
            samples = self._run_loop(cfg, adapter, tokenizer, requests, ids, texts)
        return [
            Generation(
                request_id=r.request_id,
                manifest=self._manifest(r, adapter, tokenizer, prompt, len(requests)),
                steps=tuple(steps),
                result=sample,
            )
            for r, prompt, (steps, sample) in zip(requests, ids, samples, strict=True)
        ]

    def _run_batched(self, cfg, adapter, tokenizer, requests, ids, texts):
        seed_everything(requests[0].settings.seed)
        out = decode_batch(
            adapter,
            ids,
            cfg.max_new_tokens,
            selection="planner",
            planner=build_planner_for(cfg),
            finished_rows=BATCHED_FINISHED_ROWS,
            record_steps=True,
            seeds=[r.settings.seed for r in requests],
        )
        special_ids = frozenset(adapter.spec.stop_ids)
        samples = []
        for slot, (r, row, stats) in enumerate(zip(requests, out.rows, out.stats, strict=True)):
            sample = build_result(
                row,
                tokenizer=tokenizer,
                sample_id=r.request_id,
                prompt_text=texts[slot],
                special_ids=special_ids,
                batch=stats,
                batch_meta={
                    "batch_size": len(requests),
                    "batch_index": 0,
                    "slot": slot,
                    "finished_rows": out.finished_rows,
                },
            )
            samples.append((row.steps, {**sample, "seed": r.settings.seed}))
        return samples

    def _run_loop(self, cfg, adapter, tokenizer, requests, ids, texts):
        profile = PROFILES[self.model_key]
        samples = []
        for r, prompt, text in zip(requests, ids, texts, strict=True):
            seed_everything(r.settings.seed)
            result, sample = decode_one(
                adapter=adapter,
                tokenizer=tokenizer,
                planner=build_planner_for(cfg),
                windows=build_windows_for(cfg),
                stop=profile.make_stop(adapter),
                prompt_ids=prompt,
                prompt_text=text,
                max_new_tokens=cfg.max_new_tokens,
                sample_id=r.request_id,
                seed=r.settings.seed,
            )
            samples.append((result.steps, {**sample, "seed": r.settings.seed}))
        return samples

    def _manifest(self, r: GenerationRequest, adapter, tokenizer, prompt, batch_size) -> dict:
        """One run per request; its config carries the request's own seed and the realized batch
        size (`regime.engine.batch_size`: the batch can change a row's tokens). The run id gets
        the request id so two requests in the same second never collide."""
        cfg = r.settings.to_run_config(self.model_key, batch_size=batch_size)
        manifest = make_manifest(
            cfg,
            PROFILES[self.model_key],
            self.entry,
            adapter,
            tokenizer,
            build_planner_for(cfg),
            prompt,
            dataset={"name": "chat", "split": None, "n": 1, "prompt_ids": [prompt.tolist()]},
        )
        return {**manifest, "run_id": f"{manifest['run_id']}-{r.request_id}"}
