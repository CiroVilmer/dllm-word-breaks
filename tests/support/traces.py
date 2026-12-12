"""Shared test helper: a complete run directory written by the real writer with the fake adapter."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from dllm_planners.decoding.planners.planner import Planner, build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks, SingleWindow
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.runner import run_and_write
from dllm_planners.trace.manifest import build_manifest
from tests.support.helpers import make_prompt

STOP_ID = 30
FAKE_ENTRY = {
    "hf_id": "fake/fake-model",
    "revision": "0" * 40,
    "paradigm": "full-diffusion",
    "trust_remote_code": False,
}
DTYPE = {
    "requested": "fp16",
    "effective": "float16",
    "softmax_dtype": "native",
    "attn_impl": "sdpa",
}


def make_fake_run(
    runs_root: Path,
    run_id: str,
    *,
    prompt_len: int = 40,
    k: int = 2,
    max_new_tokens: int = 64,
    model_key: str = "qwen3-0.6b-mdlm",
    hf_id: str | None = None,
    stop: bool = True,
    tokenizer: FakeTokenizer | None = None,
    planner: Planner | None = None,
    blocks: bool = True,
) -> Path:
    """Decode with the fake adapter and write the run. A stop token is forced at prompt_len + 10
    when `stop` is true. `blocks=False` decodes like a full-diffusion model (one window, no early
    exit). Returns the run directory. No model, no network."""
    fake = FakeAdapter(
        blocks=blocks,
        stop_ids=(STOP_ID,) if stop else (),
        overrides={prompt_len + 10: STOP_ID} if stop else None,
    )
    tok = tokenizer or FakeTokenizer()
    planner = planner or build_planner("top-k", k=k)
    prompt = make_prompt(prompt_len)
    manifest = build_manifest(
        run_id=run_id,
        model_key=model_key,
        model_entry={**FAKE_ENTRY, "hf_id": hf_id} if hf_id else FAKE_ENTRY,
        spec=fake.spec,
        vocab_size=fake.vocab,
        mask_token=tok.convert_ids_to_tokens([fake.spec.mask_id])[0],
        dtype=DTYPE,
        regime={"block_size": 32, "max_new_tokens": max_new_tokens},
        planner=planner.describe(),
        sampling={"temperature": 0, "top_p": None, "seed": 0},
        dataset={"name": "test", "split": None, "n": 1, "prompt_ids": [prompt.tolist()]},
    )
    run_dir, _ = run_and_write(
        adapter=fake,
        tokenizer=tok,
        planner=planner,
        windows=AbsoluteAlignedBlocks() if blocks else SingleWindow(),
        stop=StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id, early_exit=blocks),
        prompt_ids=prompt,
        prompt_text="prompt",
        max_new_tokens=max_new_tokens,
        manifest=manifest,
        runs_root=runs_root,
    )
    return run_dir


def set_adapter(run_dir: Path, step: int = 676) -> None:
    """Give the run's manifest a `model.adapter` block, as a LoRA run on the base weights has."""
    path = run_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["model"]["adapter"] = {
        "path": "adapters/fake",
        "fingerprint": "f" * 64,
        "scope": "bidirectional",
        "step": step,
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def add_sample(run_dir: Path, sample_id: str, source: Path, *, prompt_text: str) -> None:
    """Copy a sample directory into the run as `sample_id`, with its prompt text replaced."""
    target = run_dir / "samples" / sample_id
    shutil.copytree(source, target)
    result_path = target / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["prompt_text"] = prompt_text
    text = json.dumps(result, ensure_ascii=False) + "\n"
    result_path.write_text(text, encoding="utf-8", newline="\n")
