import threading
import time

import pytest

from dllm_planners.api.errors import TokenizerUnavailable
from dllm_planners.api.tokenizers import TokenizerCache, load_registry_tokenizer
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.models.registry import get_entry

HF_ID = "fake/fake-model"


def test_the_loader_runs_once_per_model_and_revision():
    calls = []

    def loader(hf_id, revision, trust_remote_code):
        calls.append((hf_id, revision, trust_remote_code))
        return FakeTokenizer()

    cache = TokenizerCache(loader)
    first = cache.get(HF_ID, "a" * 40, True)
    second = cache.get(HF_ID, "a" * 40, True)
    cache.get(HF_ID, "b" * 40, True)
    assert first is second
    assert calls == [(HF_ID, "a" * 40, True), (HF_ID, "b" * 40, True)]


def test_an_unavailable_tokenizer_becomes_an_api_error():
    def loader(hf_id, revision, trust_remote_code):
        raise OSError("not in the cache and offline")

    with pytest.raises(TokenizerUnavailable):
        TokenizerCache(loader).get(HF_ID, "a" * 40, False)


def test_a_failed_load_is_cached_and_not_retried():
    calls = []

    def loader(hf_id, revision, trust_remote_code):
        calls.append(revision)
        raise OSError("offline")

    cache = TokenizerCache(loader)
    for _ in range(3):
        with pytest.raises(TokenizerUnavailable, match="offline"):
            cache.get(HF_ID, "a" * 40, False)
    assert calls == ["a" * 40]


def test_concurrent_first_use_loads_the_tokenizer_once():
    calls = []

    def loader(hf_id, revision, trust_remote_code):
        calls.append(revision)
        time.sleep(0.05)
        return FakeTokenizer()

    cache = TokenizerCache(loader)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(cache.get(HF_ID, "a" * 40, False)))
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1
    assert len({id(tok) for tok in results}) == 1 and len(results) == 8


def test_the_default_loader_reads_the_registry_tokenizer_offline_or_skips():
    transformers = pytest.importorskip("transformers")  # noqa: F841
    entry = get_entry("qwen3-0.6b-mdlm")
    try:
        tok = load_registry_tokenizer(
            entry["hf_id"], entry["revision"], bool(entry["trust_remote_code"])
        )
    except OSError as err:
        pytest.skip(f"tokenizer snapshot not in the local HF cache: {err}")
    assert tok.convert_ids_to_tokens(151669) == "<|mask|>"
