"""Tokenizers for traces written before the presentation fields existed. Only the tokenizer is
loaded, never weights, at the revision the trace was written with [sourced: the loaders in
models/qwen3_mdlm.py and models/fast_dllm_v2.py, which use the same call with weights added].
Tests inject a loader and never touch the network."""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from dllm_planners.api.errors import TokenizerUnavailable
from dllm_planners.trace.pieces import PieceTokenizer

FAILURE_TTL_SECONDS = 60.0
"""How long a failed tokenizer load is remembered before the next request retries."""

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


@dataclass(frozen=True)
class _Failure:
    detail: str
    retry_at: float


class TokenizerCache:
    """One tokenizer per (hf_id, revision), loaded on first use. Constructing the cache loads
    nothing. Thread-safe (FastAPI runs sync routes in a thread pool): one lock per key, so a
    tokenizer is never loaded twice and a slow network load of one model does not block the
    others. A failed load is remembered for `failure_ttl` seconds, so a burst of requests does
    not hammer the Hub; after that the next request retries, so a transient network error
    does not outlive the outage."""

    def __init__(
        self,
        loader: TokenizerLoader,
        *,
        failure_ttl: float = FAILURE_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._loader = loader
        self._failure_ttl = failure_ttl
        self._clock = clock
        self._guard = threading.Lock()  # protects _key_locks only; never held during a load
        self._key_locks: dict[tuple[str, str], threading.Lock] = {}
        self._tokenizers: dict[tuple[str, str], PieceTokenizer] = {}
        self._failures: dict[tuple[str, str], _Failure] = {}

    def _lock_for(self, key: tuple[str, str]) -> threading.Lock:
        with self._guard:
            return self._key_locks.setdefault(key, threading.Lock())

    def get(self, hf_id: str, revision: str, trust_remote_code: bool) -> PieceTokenizer:
        key = (hf_id, revision)
        with self._lock_for(key):
            if key in self._tokenizers:
                return self._tokenizers[key]
            failure = self._failures.get(key)
            if failure is None or self._clock() >= failure.retry_at:
                try:
                    tokenizer = self._loader(hf_id, revision, trust_remote_code)
                except (
                    Exception
                ) as err:  # any loader failure: missing cache, bad files, remote code
                    failure = _Failure(
                        str(err) or type(err).__name__, self._clock() + self._failure_ttl
                    )
                    self._failures[key] = failure
                else:
                    self._failures.pop(key, None)
                    self._tokenizers[key] = tokenizer
                    return tokenizer
            raise TokenizerUnavailable(
                f"tokenizer {hf_id} at {revision[:12]} is neither cached nor reachable: "
                f"{failure.detail}"
            )
