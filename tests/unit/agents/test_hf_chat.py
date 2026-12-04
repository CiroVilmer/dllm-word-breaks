"""The transformers chat backend, on CPU with a fake tokenizer and model passed through `loader`."""

import re

import pytest
import torch

from dllm_planners.agents.chat import ToolCall
from dllm_planners.agents.hf_chat import IM_END_ID, HFChatModel
from dllm_planners.models.registry import load_registry

GENERATED = '<tool_call>\n{"name": "list_planners", "arguments": {}}\n</tool_call><|im_end|>'
PROMPT_IDS = [5, 6, 7, 8]
NEW_IDS = [11, 12, 13]


class FakeTokenizer:
    def __init__(self):
        self.templated = []

    def apply_chat_template(self, messages, *, tools, add_generation_prompt, tokenize):
        assert add_generation_prompt and tokenize
        self.templated.append((messages, tools))
        return list(PROMPT_IDS)

    def convert_tokens_to_ids(self, token):
        return IM_END_ID if token == "<|im_end|>" else 0

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens is False and list(ids) == NEW_IDS
        return GENERATED


class FakeModel:
    device = torch.device("cpu")

    def __init__(self):
        self.calls = []

    def generate(self, input_ids, *, generation_config, use_model_defaults):
        self.calls.append((input_ids, generation_config, use_model_defaults))
        return torch.tensor([input_ids[0].tolist() + NEW_IDS])


@pytest.fixture
def fake():
    loads = []
    tok, model = FakeTokenizer(), FakeModel()

    def loader(entry, dtype, device):
        loads.append((entry["hf_id"], dtype, device))
        return tok, model

    return loads, tok, model, loader


def test_lazy_load(fake):
    loads, _tok, _model, loader = fake
    chat = HFChatModel("qwen2.5-1.5b-instruct-ar", loader=loader, device="cpu", dtype="bf16")
    assert loads == []
    chat.chat([{"role": "user", "content": "q"}], [])
    chat.chat([{"role": "user", "content": "q"}], [])
    assert loads == [("Qwen/Qwen2.5-1.5B-Instruct", "bf16", "cpu")]


def test_chat_parses_generated_tool_call(fake):
    _loads, tok, _model, loader = fake
    chat = HFChatModel("qwen2.5-1.5b-instruct-ar", loader=loader, device="cpu", dtype="bf16")
    tools = [{"type": "function", "function": {"name": "list_planners"}}]
    reply = chat.chat([{"role": "user", "content": "q"}], tools)
    assert reply.tool_calls == [ToolCall("list_planners", {})] and reply.text == ""
    assert reply.prompt_tokens == len(PROMPT_IDS) and reply.completion_tokens == len(NEW_IDS)
    assert reply.raw == GENERATED.removesuffix("<|im_end|>")
    assert tok.templated[0][1] == tools


def test_generation_is_greedy_and_seeded(fake, monkeypatch):
    _loads, _tok, model, loader = fake
    seeds = []
    monkeypatch.setattr(torch, "manual_seed", lambda s: seeds.append(s))
    chat = HFChatModel(
        "qwen2.5-1.5b-instruct-ar",
        loader=loader,
        device="cpu",
        dtype="bf16",
        seed=7,
        max_new_tokens=99,
    )
    chat.chat([{"role": "user", "content": "q"}], [])
    _ids, cfg, use_defaults = model.calls[0]
    assert cfg.do_sample is False and cfg.eos_token_id == [IM_END_ID]
    assert cfg.max_new_tokens == 99 and use_defaults is False
    assert seeds == [7]


def test_describe_and_rejects_non_ar_model(fake):
    *_, loader = fake
    chat = HFChatModel("qwen2.5-7b-instruct-ar", loader=loader, device="cpu", dtype="bf16")
    info = chat.describe()
    entry = load_registry()["qwen2.5-7b-instruct-ar"]
    assert info["hf_id"] == entry["hf_id"] and info["revision"] == entry["revision"]
    assert info["seed"] == 0 and info["max_new_tokens"] == 1024
    with pytest.raises(ValueError, match="paradigm autoregressive"):
        HFChatModel("fast-dllm-v2-1.5b", loader=loader)


def test_wrong_stop_token_is_refused(fake):
    _loads, tok, _model, loader = fake
    tok.convert_tokens_to_ids = lambda token: 2
    chat = HFChatModel("qwen2.5-1.5b-instruct-ar", loader=loader, device="cpu", dtype="bf16")
    with pytest.raises(ValueError, match=re.escape("<|im_end|>")):
        chat.chat([{"role": "user", "content": "q"}], [])


def test_count_tokens_renders_without_generating(fake):
    _loads, _tok, model, loader = fake
    chat = HFChatModel("qwen2.5-1.5b-instruct-ar", loader=loader, device="cpu", dtype="bf16")
    assert chat.count_tokens([{"role": "user", "content": "q"}], []) == len(PROMPT_IDS)
    assert model.calls == []


def test_default_loader_never_downloads(monkeypatch):
    import transformers

    from dllm_planners.agents import hf_chat

    seen = []

    class Recorder:
        @staticmethod
        def from_pretrained(hf_id, **kwargs):
            seen.append(kwargs)
            raise OSError("stop here")

    monkeypatch.setattr(transformers, "AutoTokenizer", Recorder)
    entry = load_registry()["qwen2.5-1.5b-instruct-ar"]
    with pytest.raises(OSError):
        hf_chat.load_pretrained(entry, "bf16", "cpu")
    assert seen[-1]["local_files_only"] is True
    with pytest.raises(OSError):
        hf_chat.load_pretrained(entry, "bf16", "cpu", allow_download=True)
    assert seen[-1]["local_files_only"] is False


def test_release_drops_the_model_and_the_next_call_reloads(fake):
    loads, _tok, _model, loader = fake
    chat = HFChatModel("qwen2.5-1.5b-instruct-ar", loader=loader, device="cpu", dtype="bf16")
    chat.count_tokens([{"role": "user", "content": "hola"}], [])
    chat.release()
    chat.release()  # harmless when nothing is loaded
    chat.count_tokens([{"role": "user", "content": "hola"}], [])
    assert len(loads) == 2
