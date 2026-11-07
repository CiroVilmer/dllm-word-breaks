"""`broken_words@1` is frozen: every field of every row of one hand-built trace (an OOV word, a
co-revealed duplicate, a proper noun, a no-letters word, an accented word with punctuation) must
stay exactly as in tests/support/golden_broken_words_v1.json, written by the v1 code before
`broken_words@2` existed (2026-11-02). If this fails, v1 changed: that needs a new scorer id."""

import json
from pathlib import Path

from dllm_planners.metrics.broken_words import score_sample
from tests.support.word_traces import make_manifest, make_result, toks

GOLDEN = Path(__file__).resolve().parents[1] / "support" / "golden_broken_words_v1.json"


def golden_trace():
    tokens = toks(
        "El",
        (["equ", "ipo"], [1, 1]),
        (["equ", "ipo"], [1, 2]),
        (["gol", "aro"], [3, 3]),
        "en",
        "Madrid",
        (["2", "02"], [5, 6]),
        (["gan", "ó."], [7, 8]),
        fwd0=0,
    )
    return make_result(tokens), make_manifest()


def test_v1_rows_are_unchanged():
    rows = score_sample(*golden_trace())
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert json.loads(json.dumps(rows, ensure_ascii=False)) == expected
