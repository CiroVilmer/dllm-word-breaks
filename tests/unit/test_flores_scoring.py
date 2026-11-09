"""FLORES+ chrF++ scorer (`scoring/flores.py`): cut at the stop token, then at the first newline,
strip; per-sentence chrF++ statistics that `analysis/contrasts.chrf_metric` consumes, the corpus
score and the sacrebleu signature. Toy references only; the real-data test needs the gitignored
FLORES+ files and skips without them."""

from pathlib import Path

import pytest

pytest.importorskip("sacrebleu")

from dllm_planners.analysis.contrasts import chrf_f_score, chrf_metric  # noqa: E402
from dllm_planners.scoring.flores import (  # noqa: E402
    CHRF_WORD_ORDER,
    cut_at_newline,
    flores_cut,
    flores_text,
    score_flores,
    score_hypotheses,
)
from tests.support.word_traces import make_manifest, make_result, toks  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_cut_at_newline():
    assert cut_at_newline("Hola mundo.") == ("Hola mundo.", 0)
    assert cut_at_newline("Hola mundo.\nOtra frase.") == ("Hola mundo.", 12)
    assert cut_at_newline("Hola.\n") == ("Hola.", 1)
    # a leading newline empties the output (lm-eval's `until: ["\n"]` does the same)
    assert cut_at_newline("\nHola.") == ("", 6)


def test_text_is_cut_at_the_stop_token_first_then_at_the_newline():
    # " El equipo ganó.\nSiguiente" <stop> " basura": the stop cut drops " basura"
    result = make_result(
        toks("El", "equipo", "ganó.\nSiguiente"), sample_id="flores-es-0001", after_stop=[(" x", 9)]
    )
    text = flores_text(result, make_manifest())
    assert text.hypothesis == "El equipo ganó."
    assert text.newline_cut is True
    assert text.newline_chars_dropped == len("\nSiguiente")
    assert text.empty is False


def test_trailing_newline_or_spaces_do_not_count_as_a_change():
    result = make_result(toks("Hola", "mundo.\n"), sample_id="flores-es-0002")
    text = flores_text(result, make_manifest())
    assert text.hypothesis == "Hola mundo."
    assert text.newline_cut is False  # the stripped text is the same
    assert text.newline_chars_dropped == 1


def test_leading_newline_is_stripped_before_the_cut_not_an_empty_hypothesis():
    # OD-74: strip leading whitespace, then cut at the first newline
    result = make_result(toks("\n\nHola", "mundo"), sample_id="flores-es-0003")
    text = flores_text(result, make_manifest())
    assert text.hypothesis == "Hola mundo"
    assert text.empty is False
    only_newlines = make_result(toks("\n\n"), sample_id="flores-es-0004")
    assert flores_text(only_newlines, make_manifest()).empty is True


def test_flores_cut_returns_text_and_offsets():
    assert flores_cut("\n\nHola mundo") == ("Hola mundo", 2, 12)
    assert flores_cut("  Hola mundo. \nAdemás") == ("Hola mundo.", 2, 13)
    assert flores_cut("Hola") == ("Hola", 0, 4)
    assert flores_cut(" \n ") == ("", 3, 3)
    assert flores_cut("") == ("", 0, 0)


EDGE_STRINGS = [
    "\n\nHola mundo",
    "  \n Hola mundo.\nAdemás explico",
    "Hola mundo.\n",
    "\t Hola\nmundo",
    "Hola mundo.   ",
]


@pytest.mark.parametrize("text", EDGE_STRINGS)
def test_chrf_and_broken_words_keep_the_same_text(text):
    from dllm_planners.metrics.words import cut_result

    result = make_result(toks(text), sample_id="flores-es-0009")
    chrf_text = flores_text(result, make_manifest()).hypothesis
    _, kept = cut_result(result, {999}, newline=True)
    assert kept.strip() == chrf_text == flores_cut(text)[0]


def test_sentence_stats_feed_the_contrast_metric_and_match_sacrebleu_corpus():
    from sacrebleu.metrics.chrf import CHRF

    hyps = {"a": "El equipo ganó el partido.", "b": "La casa grande.", "c": ""}
    refs = {"a": "El equipo ganó el partido ayer.", "b": "Una casa muy grande.", "c": "Agua."}
    score = score_hypotheses(hyps, refs)
    assert [r.item_id for r in score.rows] == ["a", "b", "c"]
    n_stats = chrf_metric().n_stats
    assert all(len(r.chrf_stats) == n_stats for r in score.rows)
    expected = CHRF(word_order=2).corpus_score([hyps[k] for k in "abc"], [[refs[k] for k in "abc"]])
    assert score.corpus_chrf == pytest.approx(expected.score, abs=1e-9)
    import numpy as np

    summed = np.sum([r.chrf_stats for r in score.rows], axis=0)[None, :]
    assert float(chrf_f_score(summed)[0]) == pytest.approx(expected.score, abs=1e-9)
    assert score.signature.startswith("nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|")
    assert "version:2.6.0" in score.signature
    assert CHRF_WORD_ORDER == 2
    # per-sentence chrF++ equals sacrebleu's sentence score
    sent = CHRF(word_order=2).sentence_score(hyps["a"], [refs["a"]]).score
    assert score.rows[0].chrf == pytest.approx(sent, abs=1e-9)


def test_edge_whitespace_does_not_change_the_statistics():
    a = score_hypotheses({"x": "  Hola mundo.  "}, {"x": "Hola mundo."})
    b = score_hypotheses({"x": "Hola mundo."}, {"x": " Hola mundo.\n"})
    assert a.rows[0].chrf_stats == b.rows[0].chrf_stats
    assert a.corpus_chrf == 100.0


def test_score_flores_from_traces_reports_the_newline_cut_per_row():
    manifest = make_manifest()
    samples = [
        (make_result(toks("El", "equipo", "ganó."), sample_id="flores-es-0001"), manifest),
        (make_result(toks("La", "casa.\nOtra"), sample_id="flores-es-0002"), manifest),
    ]
    refs = {"flores-es-0001": "El equipo ganó.", "flores-es-0002": "La casa."}
    score = score_flores(samples, refs)
    rows = {r.item_id: r for r in score.rows}
    assert rows["flores-es-0001"].newline_cut is False
    assert rows["flores-es-0002"].newline_cut is True
    assert rows["flores-es-0002"].chrf == 100.0  # the cut removed the invented continuation
    assert score.n_newline_cut == 1 and score.n_empty == 0
    assert score.corpus_chrf == 100.0


def test_missing_reference_or_duplicate_item_fails_loudly():
    manifest = make_manifest()
    one = make_result(toks("Hola."), sample_id="flores-es-0001")
    with pytest.raises(KeyError, match="flores-es-0001"):
        score_flores([(one, manifest)], {})
    with pytest.raises(ValueError, match="two results"):
        score_flores([(one, manifest), (one, manifest)], {"flores-es-0001": "Hola."})


def test_real_flores_references_score_100_against_themselves():
    files = sorted((ROOT / "datasets" / "gated").glob("flores-plus-devtest-v1*.jsonl"))
    if not files:
        pytest.skip("gated FLORES+ files not present (datasets/gated/ is gitignored)")
    from dllm_planners.data.io import read_dataset

    items, _ = read_dataset(files[0])
    items = [i for i in items if i.reference][:20]
    refs = {i.id: i.reference for i in items}
    score = score_hypotheses(dict(refs), refs)
    assert score.corpus_chrf == pytest.approx(100.0)
