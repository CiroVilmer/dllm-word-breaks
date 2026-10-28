"""Prompt parity between an AR model and its paired dLLM (tokenizer-only, no weights).

Tests with real tokenizers skip when the snapshot is not in the local HF cache, like
`test_words_qwen.py`. The routing tests use fake tokenizers and always run."""

from pathlib import Path

import pytest
import torch

from dllm_planners.data.io import read_dataset
from dllm_planners.models.registry import get_entry
from dllm_planners.runs import PROFILES, RunConfig, encode_prompt, prompt_encoder, resolve_defaults

ROOT = Path(__file__).resolve().parents[2]
ITEMS, _SHA = read_dataset(ROOT / "datasets" / "es-handwritten-v1.jsonl")
CPU = torch.device("cpu")
THINK = "<think>\n\n</think>\n\n"

QWEN_PAIRS = [
    ("qwen3-0.6b-ar", "qwen3-0.6b-mdlm"),
    ("qwen2.5-1.5b-instruct-ar", "fast-dllm-v2-1.5b"),
    ("qwen2.5-7b-instruct-ar", "fast-dllm-v2-7b"),
    ("qwen2.5-7b-instruct-ar", "dream-7b-instruct"),
]
_CACHE: dict[str, object] = {}


def cached_tokenizer(key):
    """The tokenizer of registry model `key` from the local HF cache; skips when absent."""
    if key not in _CACHE:
        transformers = pytest.importorskip("transformers")
        entry = get_entry(key)
        try:
            _CACHE[key] = transformers.AutoTokenizer.from_pretrained(
                entry["hf_id"],
                revision=entry["revision"],
                trust_remote_code=entry["trust_remote_code"],
                local_files_only=True,
            )
        except (OSError, ValueError) as err:
            _CACHE[key] = None
            pytest.skip(f"tokenizer of {key} not in the local HF cache: {err}")
    tok = _CACHE[key]
    if tok is None:
        pytest.skip(f"tokenizer of {key} not in the local HF cache")
    return tok


def cached_loader(key, entry):
    return cached_tokenizer(key)


def render(tok, text, chat_kwargs):
    return tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        **chat_kwargs,
    )


@pytest.mark.parametrize("ar_key, pair", QWEN_PAIRS)
def test_ar_prompt_ids_equal_dllm(ar_key, pair):
    ar_tok = cached_tokenizer(ar_key)
    dllm_tok = cached_tokenizer(pair)
    cfg = resolve_defaults(RunConfig(model=ar_key, pairs_with=pair, chat=True))
    encode = prompt_encoder(cfg, ar_tok, CPU, cached_loader)
    chat_kwargs = PROFILES[pair].chat_kwargs
    assert ITEMS
    for item in ITEMS:
        ids = encode(item.text, item.chat)
        expected = encode_prompt(dllm_tok, item.text, item.chat, CPU, chat_kwargs)
        assert ids.tolist() == expected.tolist(), item.id
        # The AR tokenizer reads the same text into the same ids, so the AR model sees what its
        # own tokenizer would have produced from the dLLM's rendered prompt.
        text = render(dllm_tok, item.text, chat_kwargs) if item.chat else item.text
        again = ar_tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        assert again.tolist() == ids.tolist(), item.id


def test_qwen25_prompt_has_default_system():
    dllm_tok = cached_tokenizer("fast-dllm-v2-1.5b")
    ar_tok = cached_tokenizer("qwen2.5-1.5b-instruct-ar")
    text = render(dllm_tok, "Hola", PROFILES["fast-dllm-v2-1.5b"].chat_kwargs)
    assert text.startswith("<|im_start|>system\nYou are a helpful assistant.")
    # Why the AR side must not use its own template: it would say a different system prompt.
    own = render(ar_tok, "Hola", {})
    assert own.startswith("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud.")
    assert own != text


def test_qwen3_prompt_ends_with_empty_think():
    kwargs = PROFILES["qwen3-0.6b-mdlm"].chat_kwargs
    assert kwargs == {"enable_thinking": False}
    for key in ("qwen3-0.6b-mdlm", "qwen3-0.6b-ar"):
        text = render(cached_tokenizer(key), "Hola", kwargs)
        assert text.endswith("<|im_start|>assistant\n" + THINK), key


def test_llama_prompt_own_template():
    llama = cached_tokenizer("llama-3-8b-instruct-ar")
    llada = cached_tokenizer("llada-8b-instruct")
    cfg = RunConfig(model="llama-3-8b-instruct-ar", pairs_with="llada-8b-instruct", chat=True)

    def no_dllm_tokenizer(key, entry):
        raise AssertionError(f"own-template must not load {key}")

    ids = prompt_encoder(cfg, llama, CPU, no_dllm_tokenizer)("Hola", True)
    own_text = render(llama, "Hola", {})
    assert ids.tolist() == llama(own_text, add_special_tokens=False).input_ids
    llada_ids = encode_prompt(llada, "Hola", True, CPU, {})
    assert ids.tolist() != llada_ids.tolist()
    assert "system" not in own_text and "system" not in render(llada, "Hola", {})


class FakeTokenizer:
    """Records what it is asked; `tag` marks which tokenizer produced a rendering."""

    def __init__(self, tag):
        self.tag = tag
        self.templates = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        self.templates.append((messages, kwargs))
        return f"<{self.tag}>{messages[0]['content']}"

    def __call__(self, text, add_special_tokens, return_tensors):
        ids = torch.tensor([[ord(c) for c in text]])
        return type("Enc", (), {"input_ids": ids})()


def test_own_template_uses_ar_tokenizer_only():
    ar, dllm = FakeTokenizer("ar"), FakeTokenizer("dllm")
    loads = []

    def loader(key, entry):
        loads.append(key)
        return dllm

    cfg = RunConfig(model="llama-3-8b-instruct-ar", pairs_with="llada-8b-instruct", chat=True)
    ids = prompt_encoder(cfg, ar, CPU, loader)("hi", True)
    assert loads == [] and dllm.templates == []
    assert ar.templates == [([{"role": "user", "content": "hi"}], {})]
    assert ids.tolist() == [ord(c) for c in "<ar>hi"]


def test_dllm_ids_route_renders_with_the_dllm_tokenizer_and_its_kwargs():
    ar, dllm = FakeTokenizer("ar"), FakeTokenizer("dllm")
    loads = []

    def loader(key, entry):
        loads.append(key)
        return dllm

    cfg = resolve_defaults(RunConfig(model="qwen3-0.6b-ar", chat=True))
    encode = prompt_encoder(cfg, ar, CPU, loader)
    first = encode("hi", True)
    encode("again", True)
    assert loads == ["qwen3-0.6b-mdlm"]  # loaded once, not per prompt
    assert ar.templates == []
    assert dllm.templates[0] == ([{"role": "user", "content": "hi"}], {"enable_thinking": False})
    assert first.tolist() == [ord(c) for c in "<dllm>hi"]


def test_dllm_models_encode_as_before():
    tok = FakeTokenizer("d")
    cfg = RunConfig(model="qwen3-0.6b-mdlm", steps=8, planner="topk", chat=True)
    ids = prompt_encoder(cfg, tok, CPU, None)("hi", True)
    expected = encode_prompt(FakeTokenizer("d"), "hi", True, CPU, PROFILES[cfg.model].chat_kwargs)
    assert ids.tolist() == expected.tolist()
    assert tok.templates[0][1] == {"enable_thinking": False}
