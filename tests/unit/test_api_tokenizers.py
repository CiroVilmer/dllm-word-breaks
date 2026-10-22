import pytest

from dllm_planners.api.errors import TokenizerUnavailable
from dllm_planners.api.tokenizers import TokenizerCache, load_registry_tokenizer
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.models.registry import get_entry

ENTRY = {"hf_id": "fake/fake-model", "revision": "0" * 40, "trust_remote_code": False}


def test_the_loader_runs_once_per_model_and_revision():
    calls = []

    def loader(entry, revision):
        calls.append((entry["hf_id"], revision))
        return FakeTokenizer()

    cache = TokenizerCache(loader)
    first = cache.get(ENTRY, "a" * 40)
    second = cache.get(ENTRY, "a" * 40)
    cache.get(ENTRY, "b" * 40)
    assert first is second
    assert calls == [("fake/fake-model", "a" * 40), ("fake/fake-model", "b" * 40)]


def test_an_unavailable_tokenizer_becomes_an_api_error():
    def loader(entry, revision):
        raise OSError("not in the cache and offline")

    with pytest.raises(TokenizerUnavailable):
        TokenizerCache(loader).get(ENTRY, "a" * 40)


def test_the_default_loader_reads_the_registry_tokenizer_offline_or_skips():
    transformers = pytest.importorskip("transformers")  # noqa: F841
    entry = get_entry("qwen3-0.6b-mdlm")
    try:
        tok = load_registry_tokenizer(entry, entry["revision"])
    except OSError as err:
        pytest.skip(f"tokenizer snapshot not in the local HF cache: {err}")
    assert tok.convert_ids_to_tokens(151669) == "<|mask|>"
