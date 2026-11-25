"""The chat server's backend on real weights, Fast-dLLM v2 1.5B: two Spanish chat requests share
one batched job, both decode and both runs are written and readable.

HUMAN RUNS THIS (ask the group first, the 4090 is shared):
    uv run pytest -m gpu tests/gpu/test_serving_gpu.py -v -s -rs
Skipped without CUDA or without the pinned snapshot in the local HF cache. Not run by the agent
that wrote it (2026-11-25); whether it passes is unknown until a human runs it."""

import pytest
import torch

from dllm_planners.models.registry import get_entry
from dllm_planners.serving.backend import HarnessBackend
from dllm_planners.serving.store import ServerStore
from dllm_planners.serving.types import DecodeSettings, GenerationRequest
from dllm_planners.serving.worker import Worker

pytestmark = pytest.mark.gpu

MODEL_KEY = "fast-dllm-v2-1.5b"
ENTRY = get_entry(MODEL_KEY)


def snapshot_present() -> bool:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(ENTRY["hf_id"], revision=ENTRY["revision"], local_files_only=True)
    except Exception:  # any failure means "not usable locally"
        return False
    return True


def test_two_spanish_requests_share_a_job_and_are_persisted(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if not snapshot_present():
        pytest.skip("Fast-dLLM v2 1.5B snapshot not in the local HF cache")
    store = ServerStore(tmp_path)
    worker = Worker(HarnessBackend(MODEL_KEY), store, window_s=0.0)
    settings = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64, seed=0)
    prompts = ["¿Cuál es la capital de Argentina?", "Escribí una frase sobre el otoño."]
    requests = [
        GenerationRequest(
            f"r{i}", f"c{i}", 0, ({"role": "user", "content": p},), settings, False, 0.0
        )
        for i, p in enumerate(prompts)
    ]
    for r in requests:
        worker.submit(r)
    worker.start()
    records = [worker.wait(r.request_id, timeout=600) for r in requests]
    worker.stop()
    assert [rec.status for rec in records] == ["ok", "ok"], [rec.error for rec in records]
    assert records[0].batch_id == records[1].batch_id
    for rec in records:
        steps, result = store.steps_and_result(rec)
        print(f"\n{rec.request_id}: {result['output_text']!r} ({len(steps)} steps)")
        assert result["output_text"].strip() and steps
