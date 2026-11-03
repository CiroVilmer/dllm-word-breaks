"""Guards the oracle: tests/support/official_lcb.py must keep LCB's compute_metrics.py verbatim
(commit 0cfdbb4a of for-ai/language-confusion). The offline test checks the pinned SHA-256 of the
copied text (trailing whitespace ignored); the online test compares it with upstream and skips
without network."""

import hashlib
import urllib.error
import urllib.request

import pytest

from tests.support import official_lcb

COMMIT = "0cfdbb4a64502648938c456b2fa9689968f22298"
RAW = f"https://raw.githubusercontent.com/for-ai/language-confusion/{COMMIT}/compute_metrics.py"
RAW_SHA256 = "eac723cdb483fbb3bfaa7eb1caf79f59006fbcb8e45491170bb9d9937e1e6998"
STRIPPED_SHA256 = "705f3e9eaa811ae9d1e0b03b340bb1b5c60cad5d1780ce1a4c31308b904647b9"


def stripped(text):
    lines = [line.rstrip() for line in text.splitlines()]
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def test_copy_has_the_pinned_hash():
    assert official_lcb.SOURCE_SHA256 == STRIPPED_SHA256
    assert hashlib.sha256(official_lcb.SOURCE.encode()).hexdigest() == STRIPPED_SHA256


def test_only_the_import_time_block_is_skipped():
    lines = official_lcb.SOURCE.split("\n")
    main = lines.index("if __name__ == '__main__':")
    dropped = [line for line in lines[:main] if line in official_lcb.SKIPPED]
    assert dropped == list(official_lcb.SKIPPED[:5])


def test_copy_equals_the_upstream_text():
    try:
        with urllib.request.urlopen(RAW, timeout=5) as response:  # noqa: S310 (pinned https)
            raw = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        pytest.skip(f"no network: {err}")
    assert hashlib.sha256(raw).hexdigest() == RAW_SHA256
    assert stripped(raw.decode("utf-8")) == official_lcb.SOURCE
