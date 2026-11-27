"""Test helpers for the chat server: real generations from the fake adapter, and a fake backend
that never loads a model."""

from __future__ import annotations

import torch

from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.runner import decode_one
from dllm_planners.serving.events import StepStreamer, live_start_event
from dllm_planners.serving.store import Generation
from dllm_planners.trace.manifest import build_manifest
from tests.support.traces import DTYPE, FAKE_ENTRY


def fake_generation(
    request_id: str, *, seed: int = 0, prompt_len: int = 6, mnt: int = 12, emit=None
):
    """A schema-valid Generation decoded by the fake adapter (top-k k=3, one window). With
    `emit`, its live events go there as the real backend sends them."""
    fake = FakeAdapter(seed=seed)
    tok = FakeTokenizer()
    planner = build_planner("top-k", k=3)
    prompt = torch.arange(prompt_len) % 20
    streamer = None
    if emit is not None:
        emit(request_id, live_start_event(prompt_len, mnt))
        streamer = StepStreamer(request_id, tok, emit)
    result, sample = decode_one(
        adapter=fake,
        tokenizer=tok,
        planner=planner,
        windows=SingleWindow(),
        stop=StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id),
        prompt_ids=prompt,
        prompt_text="hola",
        max_new_tokens=mnt,
        sample_id=request_id,
        seed=seed,
        on_step=streamer,
    )
    manifest = build_manifest(
        run_id=f"chat-{request_id}",
        model_key="fake",
        model_entry=FAKE_ENTRY,
        spec=fake.spec,
        vocab_size=fake.vocab,
        mask_token=tok.convert_ids_to_tokens([fake.spec.mask_id])[0],
        dtype=DTYPE,
        regime={"block_size": 32, "max_new_tokens": mnt},
        planner=planner.describe(),
        sampling={"temperature": 0, "top_p": None, "seed": seed},
        dataset={"name": "chat", "split": None, "n": 1, "prompt_ids": [prompt.tolist()]},
    )
    return Generation(
        request_id=request_id, manifest=manifest, steps=tuple(result.steps), result=sample
    )


class FakeBackend:
    """A `Backend` with no model: one fake generation per request, recording each job."""

    model_key = "fake"

    def __init__(self, *, batched: bool = True, fail_on: frozenset[int] = frozenset()) -> None:
        self.batched = batched
        self.fail_on = fail_on
        self.calls: list[list[str]] = []
        self.requests: dict = {}  # request_id -> the GenerationRequest the backend received
        self.live_seen: dict[str, list[dict]] = {}  # request_id -> the live events it emitted

    def run(self, requests, emit=None):
        index = len(self.calls)
        self.calls.append([r.request_id for r in requests])
        self.requests.update({r.request_id: r for r in requests})
        if index in self.fail_on:
            raise RuntimeError(f"fake failure in job {index}")
        seen = self.live_seen

        def record(rid, event):
            seen.setdefault(rid, []).append(event)
            if emit is not None:
                emit(rid, event)

        return [fake_generation(r.request_id, seed=r.settings.seed, emit=record) for r in requests]
