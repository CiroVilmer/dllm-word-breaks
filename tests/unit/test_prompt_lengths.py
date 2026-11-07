"""Prompt-length statistics on fake counts (no tokenizer)."""

import pytest

from dllm_planners.data.prompt_lengths import CONTEXT_LIMITS, length_stats, percentile
from dllm_planners.data.schema import DatasetItem


def item(id_, lang, text):
    return DatasetItem(id=id_, lang=lang, text=text, source="s", license="l", author="a")


def test_percentile_matches_linear_interpolation():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10], 95) == 10
    assert percentile([0, 10, 20, 30, 40], 95) == pytest.approx(38.0)


def test_length_stats_per_language_and_overflow():
    items = [
        item("a-en-1", "en", "x" * 10),
        item("a-en-2", "en", "x" * 20),
        item("a-es-1", "es", "x" * 30),
        item("a-es-2", "es", "x" * 41),
    ]
    rows = length_stats(items, lambda i: len(i.text), cap=10, context=50)
    en, es = rows
    assert (en.lang, en.n, en.median, en.max, en.over) == ("en", 2, 15.0, 20, ())
    assert (es.lang, es.max, es.over) == ("es", 41, ("a-es-2",))  # 41 + 10 > 50; 30 + 10 fits


def test_context_limits_decided_values():
    assert CONTEXT_LIMITS["dream-7b-instruct"] == 2048
    assert CONTEXT_LIMITS["llada-8b-instruct"] == 4096
    assert CONTEXT_LIMITS["llama-3-8b-instruct-ar"] == 8192
