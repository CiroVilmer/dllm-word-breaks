"""Slug markers of the bench cells that more than one module parses.

A separate leaf module (no imports) so `metrics/broken_words.py` can read the markers without
importing `bench/spec.py` and what it pulls in.
"""

# slug marker of each E3b grouping arm (`k4-gopw`); co-reveal adds none
GROUPING_SLUGS = {
    "one-per-word": "gopw",
    "random-paced": "grp",
    "no-adjacent-pair": "gnap",
    "shifted-boundary": "gsb",
}
