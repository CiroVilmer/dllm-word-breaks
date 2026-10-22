"""Tokenizers for traces written before the presentation fields existed. Only the tokenizer is
loaded, never weights, at the revision the trace was written with [sourced: the loaders in
models/qwen3_mdlm.py and models/fast_dllm_v2.py, which use the same call with weights added].
Tests inject a loader and never touch the network."""

from collections.abc import Callable, Mapping
from typing import Any

from dllm_planners.api.errors import TokenizerUnavailable
from dllm_planners.trace.pieces import PieceTokenizer

TokenizerLoader = Callable[[Mapping[str, Any], str], PieceTokenizer]


def load_registry_tokenizer(entry: Mapping[str, Any], revision: str) -> PieceTokenizer:
    """Tokenizer of a registry entry at `revision`. Reads the HF cache first and goes online only
    when the file is missing. The remote-code import filter is the one the adapters use."""
    import transformers

    from dllm_planners.models.qwen3_mdlm import ignoring_remote_imports

    with ignoring_remote_imports():
        return transformers.AutoTokenizer.from_pretrained(
            str(entry["hf_id"]),
            revision=revision,
            trust_remote_code=bool(entry["trust_remote_code"]),
        )


class TokenizerCache:
    """One tokenizer per (hf_id, revision), loaded on first use. Constructing the cache loads
    nothing."""

    def __init__(self, loader: TokenizerLoader) -> None:
        self._loader = loader
        self._tokenizers: dict[tuple[str, str], PieceTokenizer] = {}

    def get(self, entry: Mapping[str, Any], revision: str) -> PieceTokenizer:
        key = (str(entry["hf_id"]), revision)
        if key not in self._tokenizers:
            try:
                self._tokenizers[key] = self._loader(entry, revision)
            except OSError as err:
                raise TokenizerUnavailable(
                    f"tokenizer {key[0]} at {revision[:12]} is neither cached nor reachable: {err}"
                ) from err
        return self._tokenizers[key]
