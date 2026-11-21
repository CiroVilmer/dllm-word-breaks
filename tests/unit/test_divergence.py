"""First-divergence mechanism analysis (analysis/divergence.py) on small synthetic result dicts."""

import numpy as np
import pytest

from dllm_planners.analysis.divergence import (
    CATEGORIES,
    TYPES,
    bootstrap_ols,
    bootstrap_overrep,
    classify,
    conf_bin,
    coreveal_flags,
    in_scored_text,
    ols,
    overrep,
    prepare,
    same_word_pairs,
    scored_token_count,
)

STOP = 151645
STOP_PIECE = "<|im_end|>"
_VOCAB: dict[str, int] = {}


def _id(piece: str) -> int:
    if piece == STOP_PIECE:
        return STOP
    return _VOCAB.setdefault(piece, 1000 + len(_VOCAB))


def make_result(pieces, fwds=None, confs=None, *, stop=True, after_stop=()):
    """A result.json-like dict: one token per piece, char_span over the joined text, a stop token
    (and optional tokens after it) appended."""
    pieces = list(pieces)
    fwds = list(fwds) if fwds is not None else list(range(1, len(pieces) + 1))
    confs = list(confs) if confs is not None else [0.9] * len(pieces)
    all_pieces = pieces + ([STOP_PIECE] if stop else []) + list(after_stop)
    all_fwds = fwds + [fwds[-1] + 1 + k for k in range(len(all_pieces) - len(pieces))]
    all_confs = confs + [0.99] * (len(all_pieces) - len(pieces))
    tokens, text = [], ""
    for k, (p, f, c) in enumerate(zip(all_pieces, all_fwds, all_confs, strict=True)):
        start = len(text)
        text += p
        tokens.append(
            {
                "pos": 10 + k,
                "id": _id(p),
                "piece": p,
                "reveal_fwd": f,
                "conf": c,
                "char_span": [start, len(text)],
            }
        )
    return {
        "output_ids": [t["id"] for t in tokens],
        "output_text": text,
        "stopped_by": "stop_token" if stop else "length",
        "tokens": tokens,
        "totals": {},
    }


def run(l2r, pard):
    stops = {STOP}
    return classify(prepare(l2r, stops, stops), prepare(pard, stops, stops))


# --- co-reveal flags and typing --------------------------------------------------------------


def test_coreveal_flags_mark_tokens_sharing_the_left_neighbours_forward():
    tokens = [{"reveal_fwd": f} for f in [1, 1, 2, 2, 2, 3]]
    assert coreveal_flags(tokens) == [False, True, False, True, True, False]
    assert coreveal_flags([]) == []


def test_types_cover_word_start_internal_digit_punct_and_other():
    res = make_result(["Ho", "la", ",", " 12", "\n", " gato", ""])
    prep = prepare(res, {STOP}, {STOP})
    assert prep.types == [
        "word_start",
        "word_internal",
        "punct_space",
        "digit",
        "punct_space",
        "word_start",
        "other",
    ]
    assert set(prep.types) <= set(TYPES)


def test_prepare_cuts_at_the_stop_token():
    prep = prepare(make_result(["Hola"], after_stop=[" extra"]), {STOP}, {STOP})
    assert prep.ids == [_id("Hola")]
    assert len(prep.tokens) == len(prep.types) == len(prep.coreveal) == 1


# --- first-divergence classification ---------------------------------------------------------


def test_identical_outputs():
    a = make_result(["Hola", " mundo"])
    b = make_result(["Hola", " mundo"], fwds=[1, 1])
    div = run(a, b)
    assert div.identical and div.d is None and div.category is None


def test_divergence_after_the_stop_token_does_not_count():
    a = make_result(["Hola"], after_stop=[" a"])
    b = make_result(["Hola"], after_stop=[" b"])
    assert run(a, b).identical


def test_length_only_difference():
    div = run(make_result(["Hola", " mundo"]), make_result(["Hola", " mundo", "."]))
    assert not div.identical and div.d == 2 and div.category == "length"
    assert div.pard_conf == pytest.approx(0.9)  # PARD has a token at d
    assert div.l2r_type is None  # L2R does not
    div = run(make_result(["Hola", " mundo", "."]), make_result(["Hola", " mundo"]))
    assert div.category == "length" and div.pard_conf is None and div.l2r_type == "punct_space"


def test_not_co_revealed():
    div = run(make_result(["Hola", " mundo"]), make_result(["Hola", " gente"], fwds=[1, 2]))
    assert div.d == 1 and div.category == "not_co_revealed"
    assert div.l2r_type == "word_start"


def test_first_token_is_never_co_revealed():
    div = run(make_result(["Hola"]), make_result(["Chau"], fwds=[1]))
    assert div.d == 0 and div.category == "not_co_revealed"


@pytest.mark.parametrize(
    ("l2r", "pard", "category"),
    [
        (["Ho", "la", " mundo"], ["Ho", "ra", " mundo"], "co_word_internal"),
        (["El", " 12", "."], ["El", " 13", "."], "co_digit"),
        (["El", " gato", "."], ["El", " perro", "."], "co_word_start"),
        (["Hola", ",", " sí"], ["Hola", ".", " sí"], "co_punct_space"),
        (["Hola", "a", " sí"], ["Hola", "", " sí"], "co_other"),
    ],
)
def test_co_revealed_types(l2r, pard, category):
    confs = [0.9, 0.42, 0.9]
    div = run(make_result(l2r), make_result(pard, fwds=[1, 1, 2], confs=confs))
    assert div.d == 1 and div.category == category
    assert div.pard_conf == pytest.approx(0.42)
    assert category in CATEGORIES


# --- same-word co-revealed pairs -------------------------------------------------------------


def test_same_word_pairs_counts_adjacent_pieces_of_one_word_with_equal_forward():
    # "Hola" (Ho, la: same fwd) ", " "mundo" (mun, do: different) " casa" (ca, sa: same)
    # and " el" (one piece) revealed with the previous word: not a same-word pair.
    res = make_result(
        ["Ho", "la", ",", " mun", "do", " ca", "sa", " el"],
        fwds=[1, 1, 1, 2, 3, 4, 4, 4],
    )
    prep = prepare(res, {STOP}, {STOP})
    assert prep.n_sameword == same_word_pairs(prep.words) == 2
    assert prep.n_coreveal == 4  # la , sa el


# --- FLORES scored text ----------------------------------------------------------------------


def test_scored_token_count_and_in_scored_text():
    res = make_result(["Hola", " mundo", "\n", "extra"])
    n = scored_token_count(res, {STOP})
    assert n == 2  # the cut ends at the newline: the newline token and "extra" are dropped
    assert in_scored_text(1, n, n)
    assert not in_scored_text(2, n, n)
    assert in_scored_text(2, n, 5)  # kept by one of the two scored texts


# --- aggregation -----------------------------------------------------------------------------


def test_conf_bins_edges():
    assert conf_bin(0.0) == "[0, 0.5)"
    assert conf_bin(0.4999) == "[0, 0.5)"
    assert conf_bin(0.5) == "[0.5, 0.8)"
    assert conf_bin(0.8) == "[0.8, 0.95)"
    assert conf_bin(0.95) == "[0.95, 1]"
    assert conf_bin(1.0) == "[0.95, 1]"


def test_overrep_and_bootstrap():
    # two types; first divergences: 3 of type 0, 1 of type 1; baseline co-revealed 50/50
    div = np.array([[1, 0], [1, 0], [1, 0], [0, 1]])
    base = np.array([[5, 5], [5, 5], [5, 5], [5, 5]])
    point = overrep(div, base)
    assert point == pytest.approx([0.75 / 0.5, 0.25 / 0.5])
    est, lo, hi = bootstrap_overrep(div, base, n_resamples=200, seed=0)
    assert est == pytest.approx(point)
    assert np.all(lo <= est + 1e-12) and np.all(est <= hi + 1e-12)


def test_overrep_undefined_without_first_divergences():
    out = overrep(np.zeros((2, 2)), np.ones((2, 2)))
    assert np.all(np.isnan(out))


def test_ols_recovers_a_known_linear_relation():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 50, size=40).astype(float)
    z = rng.integers(10, 500, size=40).astype(float)
    y = 2.0 + 3.0 * x - 0.5 * z
    X = np.column_stack([x, z])
    assert ols(y, X) == pytest.approx([2.0, 3.0, -0.5])
    est, lo, hi = bootstrap_ols(y, X, n_resamples=100, seed=0)
    assert est == pytest.approx([2.0, 3.0, -0.5])
    assert lo == pytest.approx(est, abs=1e-6) and hi == pytest.approx(est, abs=1e-6)
