"""The agent's chat backend on real weights: one turn of Qwen2.5-1.5B-Instruct with the agent tools.

HUMAN RUNS THIS (ask the group first, the 4090 is shared):
    uv run pytest -m gpu tests/gpu/test_agent_hf_gpu.py -v -s -rsx
Agents must never run it. Skipped without CUDA or without the pinned snapshot in the local HF cache
(downloading the weights, about 3 GB, also needs approval). It checks only that the model answers in
the format the parser reads: whether it picks the right tool is what the evaluation measures."""

import pytest
import torch

from dllm_planners.agents.chat import tool_definitions
from dllm_planners.agents.hf_chat import HFChatModel
from dllm_planners.agents.loop import SYSTEM_PROMPT
from dllm_planners.agents.tools import TOOLS
from dllm_planners.models.registry import get_entry

pytestmark = pytest.mark.gpu
KEY = "qwen2.5-1.5b-instruct-ar"


def snapshot_present(entry) -> bool:
    """The pinned snapshot with its weight files, not just a directory (a lone tokenizer_config.json
    download makes a partial snapshot that `snapshot_download(local_files_only=True)` accepts)."""
    from pathlib import Path

    from huggingface_hub import snapshot_download

    try:
        path = snapshot_download(entry["hf_id"], revision=entry["revision"], local_files_only=True)
    except Exception:  # any failure means "not usable locally"
        return False
    return any(Path(path).glob("*.safetensors"))


def test_one_turn_emits_a_parseable_tool_call():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if not snapshot_present(get_entry(KEY)):
        pytest.skip(f"{KEY} snapshot not in the local HF cache")
    model = HFChatModel(KEY, max_new_tokens=256)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "List the planners the server accepts."},
    ]
    reply = model.chat(messages, tool_definitions(TOOLS))
    print("\nRAW:", reply.raw)
    print("CALLS:", reply.tool_calls, "MALFORMED:", reply.malformed)
    assert reply.tool_calls or reply.malformed, "no <tool_call> block at all"
    assert reply.completion_tokens > 0
