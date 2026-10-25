"""Guards the oracle: tests/support/official_dream.py must stay a verbatim copy of Dream's
generation_utils.py at revision 05334cb9faaf763692dcf9d8737c642be2b2a6ae of
Dream-org/Dream-v0-Instruct-7B. The offline test compares the SHA-256 of the copied lines
(trailing whitespace ignored) with the hash of the upstream file; the online test compares the text
itself and skips without network."""

import hashlib
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REVISION = "05334cb9faaf763692dcf9d8737c642be2b2a6ae"
RAW = f"https://huggingface.co/Dream-org/Dream-v0-Instruct-7B/raw/{REVISION}/generation_utils.py"
COPY = Path(__file__).resolve().parents[1] / "support" / "official_dream.py"
MARKER = f"# ---- generation_utils.py @ {REVISION} (verbatim) ----"
UPSTREAM_SHA256 = "84dad3fb85e3820b3222d3f907d432a4d9231cafbb710bd7bccb06e3abfbdd5b"
REQUEST_TIMEOUT_S = 5


def stripped(text):
    lines = [line.rstrip() for line in text.splitlines()]
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def copied_lines():
    lines = stripped(COPY.read_text(encoding="utf-8"))
    return lines[lines.index(MARKER) + 1 :]


def test_copy_has_the_upstream_hash():
    assert hashlib.sha256("\n".join(copied_lines()).encode()).hexdigest() == UPSTREAM_SHA256


def test_copy_equals_the_upstream_text():
    try:
        with urllib.request.urlopen(RAW, timeout=REQUEST_TIMEOUT_S) as response:
            upstream = response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        pytest.skip(f"upstream file not reachable: {err}")
    assert copied_lines() == stripped(upstream)
