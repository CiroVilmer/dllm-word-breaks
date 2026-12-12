"""Grep-level check that the root docs describe the AR baselines (plan Task 7, AC9).

Not a behaviour test: it only keeps the speed script and the `autoregressive` rate kind or
paradigm from disappearing out of the docs a reader starts with.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ["ARCHITECTURE.md", "README.md", "README.es.md", "AGENTS.md"]
# `autoregressive` inside a code span, e.g. `paradigm: autoregressive` or `kind: autoregressive`.
# A code span only: prose "semi-autoregressive" (dLLM block decoding) must not satisfy it.
AR_TERM = re.compile(r"`[^`\n]*(?<![-\w])autoregressive[^`\n]*`")


@pytest.mark.parametrize("doc", DOCS)
def test_docs_mention_speed_script(doc: str) -> None:
    text = (ROOT / doc).read_text(encoding="utf-8")
    assert "speed_ar.py" in text, f"{doc} does not mention speed_ar.py"


@pytest.mark.parametrize("doc", DOCS)
def test_docs_mention_autoregressive_kind(doc: str) -> None:
    text = (ROOT / doc).read_text(encoding="utf-8")
    assert AR_TERM.search(text), f"{doc} has no code span with autoregressive"
