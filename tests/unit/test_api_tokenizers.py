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


def test_any_loader_exception_is_a_tokenizer_failure_and_is_remembered():
    calls = []

    def loader(hf_id, revision, trust_remote_code):
        calls.append(revision)
        raise ValueError("bad tokenizer files")

    cache = TokenizerCache(loader, failure_ttl=60.0, clock=lambda: 1000.0)
    for _ in range(2):
        with pytest.raises(TokenizerUnavailable, match="bad tokenizer files"):
            cache.get(HF_ID, "a" * 40, False)
    assert len(calls) == 1


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_a_failed_load_is_remembered_within_the_ttl_and_retried_after_it():
    calls = []
    outcomes = [OSError("offline"), FakeTokenizer()]

    def loader(hf_id, revision, trust_remote_code):
        calls.append(revision)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    clock = FakeClock()
    cache = TokenizerCache(loader, failure_ttl=60.0, clock=clock)
    with pytest.raises(TokenizerUnavailable, match="offline"):
        cache.get(HF_ID, "a" * 40, False)
    clock.now += 59.0
    with pytest.raises(TokenizerUnavailable, match="offline"):
        cache.get(HF_ID, "a" * 40, False)
    assert calls == ["a" * 40]
    clock.now += 2.0  # past the ttl: the next request retries and now succeeds
    assert cache.get(HF_ID, "a" * 40, False) is not None
    assert calls == ["a" * 40, "a" * 40]
    cache.get(HF_ID, "a" * 40, False)  # a success is cached for good
    assert len(calls) == 2


def test_a_second_failure_after_the_ttl_starts_a_new_ttl():
    calls = []

    def loader(hf_id, revision, trust_remote_code):
        calls.append(revision)
        raise OSError("still offline")

    clock = FakeClock()
    cache = TokenizerCache(loader, failure_ttl=60.0, clock=clock)
    for step in (0.0, 61.0, 30.0):
        clock.now += step
        with pytest.raises(TokenizerUnavailable, match="still offline"):
            cache.get(HF_ID, "a" * 40, False)
    assert len(calls) == 2


def test_a_slow_load_of_one_model_does_not_block_another():
    started, release = threading.Event(), threading.Event()

    def loader(hf_id, revision, trust_remote_code):
        if hf_id == "slow/model":
            started.set()
            assert release.wait(timeout=5)
        return FakeTokenizer()

    cache = TokenizerCache(loader)
    slow = threading.Thread(target=lambda: cache.get("slow/model", "a" * 40, False))
    slow.start()
    try:
        assert started.wait(timeout=5)
        done = threading.Event()
        quick = threading.Thread(target=lambda: (cache.get(HF_ID, "a" * 40, False), done.set()))
        quick.start()
        assert done.wait(timeout=2), "loading model B was blocked by the slow load of model A"
        quick.join()
    finally:
        release.set()
        slow.join()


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
