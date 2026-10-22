"""Tokenizers for traces written before the presentation fields existed. Only the tokenizer is
loaded, never weights, at the revision the trace was written with [sourced: the loaders in
models/qwen3_mdlm.py and models/fast_dllm_v2.py, which use the same call with weights added].
Tests inject a loader and never touch the network."""

import threading
from collections.abc import Callable

from dllm_planners.api.errors import TokenizerUnavailable
from dllm_planners.trace.pieces import PieceTokenizer

TokenizerLoader = Callable[[str, str, bool], PieceTokenizer]
"""(hf_id, revision, trust_remote_code) -> tokenizer."""


def load_registry_tokenizer(hf_id: str, revision: str, trust_remote_code: bool) -> PieceTokenizer:
    """Tokenizer of `hf_id` at `revision`. Reads the HF cache first and goes online only when the
    file is missing. The remote-code import filter is the one the adapters use."""
    import transformers

    from dllm_planners.models.qwen3_mdlm import ignoring_remote_imports

    with ignoring_remote_imports():
        return transformers.AutoTokenizer.from_pretrained(
            hf_id, revision=revision, trust_remote_code=trust_remote_code
        )


class TokenizerCache:
    """One tokenizer per (hf_id, revision), loaded on first use. Constructing the cache loads
    nothing. Thread-safe (FastAPI runs sync routes in a thread pool): one lock, so a tokenizer
    is never loaded twice. A failed load is remembered for the life of the process: a missing
    snapshot does not appear by asking again, and retries would hammer the Hub."""

    def __init__(self, loader: TokenizerLoader) -> None:
        self._loader = loader
        self._lock = threading.Lock()
        self._tokenizers: dict[tuple[str, str], PieceTokenizer] = {}
        self._failures: dict[tuple[str, str], str] = {}

    def get(self, hf_id: str, revision: str, trust_remote_code: bool) -> PieceTokenizer:
        key = (hf_id, revision)
        with self._lock:
            if key in self._tokenizers:
                return self._tokenizers[key]
            if key not in self._failures:
                try:
                    self._tokenizers[key] = self._loader(hf_id, revision, trust_remote_code)
                    return self._tokenizers[key]
                except OSError as err:
                    self._failures[key] = str(err)
            raise TokenizerUnavailable(
                f"tokenizer {hf_id} at {revision[:12]} is neither cached nor reachable: "
                f"{self._failures[key]}"
            )
