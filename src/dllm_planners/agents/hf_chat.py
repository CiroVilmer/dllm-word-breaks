"""A local open-weights instruct model as the agent's `ChatModel` (no paid API, spec phase 4).

Loads tokenizer and weights pinned in `configs/models.yaml` on the first `chat` (never at
construction), renders the history with the model's own chat template and its tool support,
generates greedily through `models.ar.generate_greedy` (the harness config that keeps a repo's
`generation_config.json` from leaking in) and parses Qwen2.5 `<tool_call>` blocks. The template and
stop token were measured for `qwen2.5-7b-instruct-ar` and `qwen2.5-1.5b-instruct-ar` (identical
templates) [measured: research note 2026-11-25-agent-loop-local-model]; another family needs its
own parser before it is used here."""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import torch

from dllm_planners.agents.chat import ChatReply
from dllm_planners.agents.qwen_format import parse_tool_calls
from dllm_planners.models.ar import generate_greedy
from dllm_planners.models.registry import load_registry

IM_END = "<|im_end|>"
IM_END_ID = 151645

# (registry entry, dtype name, device) -> (tokenizer, model)
Loader = Callable[[dict, str, str], tuple[Any, Any]]


def load_pretrained(
    entry: dict, dtype: str, device: str, *, allow_download: bool = False
) -> tuple[Any, Any]:
    """Tokenizer and weights at the pinned revision, from the local HF cache only unless
    `allow_download` (the weights are over the 2 GB that AGENTS.md says to ask about)."""
    import transformers

    from dllm_planners.runs.config import resolve_dtype

    common = {
        "revision": entry["revision"],
        "trust_remote_code": entry["trust_remote_code"],
        "local_files_only": not allow_download,
    }
    tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **common)
    loader = getattr(transformers, entry["loader"])
    model = loader.from_pretrained(entry["hf_id"], dtype=resolve_dtype(dtype), **common)
    return tokenizer, model.to(device).eval()


class HFChatModel:
    def __init__(
        self,
        model_key: str,
        *,
        registry: dict | None = None,
        device: str = "cuda",
        dtype: str = "auto",
        max_new_tokens: int = 1024,
        seed: int = 0,
        loader: Loader | None = None,
        allow_download: bool = False,
    ):
        registry = registry if registry is not None else load_registry()
        if model_key not in registry:
            raise KeyError(f"unknown model {model_key!r}")
        self.entry = registry[model_key]
        if self.entry.get("paradigm") != "autoregressive":
            raise ValueError(
                f"{model_key} is not an instruct chat model: the agent needs paradigm "
                f"autoregressive, got {self.entry.get('paradigm')!r}"
            )
        self.model_key = model_key
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.allow_download = allow_download
        self._loader = loader or (
            lambda entry, dtype_name, dev: load_pretrained(
                entry, dtype_name, dev, allow_download=allow_download
            )
        )
        self._loaded: tuple[Any, Any] | None = None

    def describe(self) -> dict:
        return {
            "model_key": self.model_key,
            "hf_id": self.entry["hf_id"],
            "revision": self.entry["revision"],
            "dtype": self.dtype,
            "device": self.device,
            "seed": self.seed,
            "max_new_tokens": self.max_new_tokens,
            "decoding": "greedy",
        }

    def _load(self) -> tuple[Any, Any]:
        if self._loaded is None:
            tokenizer, model = self._loader(self.entry, self.dtype, self.device)
            if tokenizer.convert_tokens_to_ids(IM_END) != IM_END_ID:
                raise ValueError(f"{IM_END} is not id {IM_END_ID} in this tokenizer")
            self._loaded = tokenizer, model
        return self._loaded

    def release(self) -> None:
        """Drop the model and give its cached CUDA memory back; the next call reloads it (the
        persona and server models take turns on the GPU, design 2026-12-04)."""
        self._loaded = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _render(self, messages: list[dict], tools: list[dict]) -> list[int]:
        tokenizer, _model = self._load()
        return tokenizer.apply_chat_template(
            messages, tools=tools or None, add_generation_prompt=True, tokenize=True
        )

    def count_tokens(self, messages: list[dict], tools: list[dict]) -> int:
        return len(self._render(messages, tools))

    def chat(self, messages: list[dict], tools: list[dict]) -> ChatReply:
        tokenizer, model = self._load()
        prompt = self._render(messages, tools)
        input_ids = torch.tensor(prompt, dtype=torch.long, device=model.device)
        torch.manual_seed(self.seed)
        out = generate_greedy(model, input_ids, (IM_END_ID,), IM_END_ID, self.max_new_tokens)
        new_ids = out[len(prompt) :]
        raw = tokenizer.decode(new_ids, skip_special_tokens=False).split(IM_END, 1)[0]
        text, calls, malformed = parse_tool_calls(raw)
        return ChatReply(text, calls, malformed, len(prompt), len(new_ids), raw)
