"""Guards the oracle: the code copied into tests/support/official_mdlm.py must stay verbatim.

The two copied blocks are the lines utils.py L6-L83 and mdlm.py L16-L238 of
https://github.com/ZHZisZZ/dllm at commit ca176752fbceec49c6b4777a2c18ae88e4eb10ed. The offline
test compares their SHA-256 (trailing whitespace ignored) with the hashes computed from the
upstream file at that commit; the online test compares the text itself and skips without network.

The reduced alpha/base section (`LinearAlphaScheduler`, `BaseSampler` and the small dataclasses,
between the alpha.py and utils.py markers) is not a line range of any upstream file, so it has no
upstream hash: `REDUCED_SHA256` pins the reviewed text of that section (it reaches `sample` through
`scheduler.reverse_mask_prob`, so a silent change there would change the schedule).
"""

import hashlib
import urllib.error
import urllib.request
from pathlib import Path

import pytest

COMMIT = "ca176752fbceec49c6b4777a2c18ae88e4eb10ed"
RAW = f"https://raw.githubusercontent.com/ZHZisZZ/dllm/{COMMIT}/dllm/core/samplers/"
TRANSCRIPTION = Path(__file__).resolve().parents[1] / "support" / "official_mdlm.py"
ALPHA_MARKER = "# ---- dllm/core/schedulers/alpha.py (reduced) ----"
UTILS_MARKER = "# ---- dllm/core/samplers/utils.py ----"
MDLM_MARKER = "# ---- dllm/core/samplers/mdlm.py"
UPSTREAM = {  # file -> (first line, last line, 1-based inclusive, sha256 of those lines)
    "utils.py": (6, 83, "83cdad60f0bc14f25e262c8e115c9a4a9c9da0e52cb65568bc86efaa97f6382f"),
    "mdlm.py": (16, 238, "d547fa4e0488da77a909349dee364189cc17476ed00177667326b22b3738591a"),
}


REDUCED_SHA256 = "125a7dbe98d405ed47b27995cb361a501f653848972604131a059df7e6b264a1"
REQUEST_TIMEOUT_S = 5  # fail fast offline instead of hanging the suite


def stripped(text):
    return [line.rstrip() for line in text.splitlines()]


def digest(lines):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def drop_trailing_blanks(lines):
    lines = list(lines)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def copied_blocks():
    lines = stripped(TRANSCRIPTION.read_text(encoding="utf-8"))
    alpha_at = lines.index(ALPHA_MARKER)
    utils_at = lines.index(UTILS_MARKER)
    mdlm_at = next(i for i, line in enumerate(lines) if line.startswith(MDLM_MARKER))
    return {
        "reduced": drop_trailing_blanks(lines[alpha_at + 1 : utils_at]),
        "utils.py": drop_trailing_blanks(lines[utils_at + 1 : mdlm_at]),
        "mdlm.py": drop_trailing_blanks(lines[mdlm_at + 1 :]),
    }


@pytest.mark.parametrize("name", UPSTREAM)
def test_copied_block_has_the_upstream_hash(name):
    assert digest(copied_blocks()[name]) == UPSTREAM[name][2]


def test_reduced_alpha_and_base_section_has_the_pinned_hash():
    assert digest(copied_blocks()["reduced"]) == REDUCED_SHA256


@pytest.mark.parametrize("name", UPSTREAM)
def test_copied_block_equals_the_upstream_text(name):
    first, last, _ = UPSTREAM[name]
    try:
        with urllib.request.urlopen(
            RAW + name, timeout=REQUEST_TIMEOUT_S
        ) as response:  # read as text only
            upstream = response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        pytest.skip(f"upstream file not reachable: {err}")
    assert copied_blocks()[name] == stripped(upstream)[first - 1 : last]
