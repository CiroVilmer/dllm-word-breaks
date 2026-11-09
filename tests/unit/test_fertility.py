"""Table 35: tokens per word and multi-token words (CPU, fake offsets, synthetic sentences)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

from dllm_planners.tokenization.fertility import (
    TokenizerSpec,
    WordTokenStats,
    fertility_table,
    word_token_stats,
)

ROOT = Path(__file__).resolve().parents[2]


def test_one_token_word():
    s = word_token_stats("casa", [(0, 4)])
    assert (s.words, s.tokens, s.assigned_tokens, s.multi_token_words) == (1, 1, 1, 0)
    assert s.words_without_tokens == 0


def test_two_token_word_is_multi():
    s = word_token_stats("casas", [(0, 3), (3, 5)])
    assert (s.words, s.tokens, s.assigned_tokens, s.multi_token_words) == (1, 2, 2, 1)


def test_leading_space_token_counts_for_its_word():
    s = word_token_stats("a casa", [(0, 1), (1, 6)])
    assert (s.words, s.tokens, s.assigned_tokens, s.multi_token_words) == (2, 2, 2, 0)


def test_punctuation_counted_in_all_not_assigned():
    s = word_token_stats("ab cd", [(0, 1), (1, 2), (2, 3), (3, 5)])
    assert (s.words, s.tokens, s.assigned_tokens, s.multi_token_words) == (2, 4, 3, 1)
    s = word_token_stats("¿Cómo estás?", [(0, 1), (1, 3), (3, 5), (5, 11), (11, 12)])
    assert (s.words, s.tokens, s.assigned_tokens, s.multi_token_words) == (2, 5, 3, 1)


def test_token_spanning_two_words_goes_to_first():
    s = word_token_stats("a-b", [(0, 3)])
    assert (s.words, s.tokens, s.assigned_tokens, s.multi_token_words) == (2, 1, 1, 0)
    assert s.words_without_tokens == 1


def test_digits_are_not_words():
    s = word_token_stats("123 !!", [(0, 3), (3, 6)])
    assert (s.words, s.tokens, s.assigned_tokens) == (0, 2, 0)


def test_add():
    a = word_token_stats("ab cd", [(0, 1), (1, 2), (2, 3), (3, 5)])
    b = word_token_stats("a-b", [(0, 3)])
    t = a + b
    assert isinstance(t, WordTokenStats)
    assert (t.words, t.tokens, t.assigned_tokens, t.multi_token_words) == (4, 5, 4, 1)


def _chars(text):  # one token per character
    return [(i, i + 1) for i in range(len(text))]


def _specs():
    return {
        "fake": TokenizerSpec(
            tokenizer_id="fake", revision="r0", models="m", offsets=lambda t: _chars(t)
        ),
    }


SENTS = {
    "es": ["casas azules", "hola amigo", "uno dos tres", "el sol"] * 5,
    "en": ["a b", "the cat", "go on now", "it is"] * 5,
}


def test_table_rows_and_values():
    rows = fertility_table(SENTS, _specs(), n_resamples=200, seed=0)
    assert [(r["tokenizer_id"], r["lang"]) for r in rows] == [("fake", "es"), ("fake", "en")]
    es, en = rows
    assert es["revision"] == "r0" and es["text_source"] == "flores-devtest-ref"
    # one token per char: es words 2+2+3+2=9 per 4 sentences... tokens/word is chars/word
    assert es["words"] == 45
    assert es["tokens_per_word_all"] == pytest.approx(sum(len(s) for s in SENTS["es"]) / 45)
    # one token per char: es has 200 chars, 175 letters, 45 words, all >= 2 letters
    assert es["tokens_per_word_all"] == 200 / 45
    assert es["tokens_per_word_assigned"] == 175 / 45
    assert es["pct_multi_token"] == 100.0
    # en: 120 chars, 95 letters, 45 words of which 10 are single letters ("a", "b")
    assert en["tokens_per_word_all"] == 120 / 45
    assert en["tokens_per_word_assigned"] == 95 / 45
    assert en["pct_multi_token"] == 100 * 35 / 45
    assert es["es_en_ratio_tpw"] == (200 / 45) / (120 / 45)
    assert en["es_en_ratio_tpw"] == es["es_en_ratio_tpw"]
    # seed-0 bootstrap endpoints, 200 resamples (literals pinned from the first run)
    ap = pytest.approx
    assert (es["tpw_ci_lo"], es["tpw_ci_hi"]) == (ap(4.041489361702128), ap(4.844761904761905))
    assert (es["multi_ci_lo"], es["multi_ci_hi"]) == (100.0, 100.0)
    assert (en["tpw_ci_lo"], en["tpw_ci_hi"]) == (ap(2.363241106719368), ap(2.8890070921985815))
    assert (en["multi_ci_lo"], en["multi_ci_hi"]) == (
        ap(58.11461794019934),
        ap(91.48936170212765),
    )


def test_ci_reproducible_and_seeded():
    a = fertility_table(SENTS, _specs(), n_resamples=300, seed=0)
    b = fertility_table(SENTS, _specs(), n_resamples=300, seed=0)
    c = fertility_table(SENTS, _specs(), n_resamples=300, seed=1)
    assert a == b
    assert a != c


def test_ci_degenerate_identical_sentences():
    rows = fertility_table(
        {"es": ["ab cd"] * 10, "en": ["ab"] * 10}, _specs(), n_resamples=100, seed=0
    )
    es = rows[0]
    assert es["tpw_ci_lo"] == es["tpw_ci_hi"] == es["tokens_per_word_all"]


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "fertility_cli", ROOT / "scripts" / "fertility.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_fails_clearly_without_gated_file(tmp_path, capsys):
    cli = _load_cli()
    rc = cli.main(["--out-dir", str(tmp_path / "t"), "--datasets-dir", str(tmp_path)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "flores-plus-devtest-v1.jsonl" in err and "build_benchmarks.py" in err
    assert not (tmp_path / "t" / "35.csv").exists()


def test_cli_writes_outputs_with_injected_tokenizers(tmp_path):
    import json

    cli = _load_cli()
    cli.FLORES_DEVTEST_SENTENCES = len(SENTS["es"])
    rows = []
    for lang, sents in SENTS.items():
        for i, s in enumerate(sents):
            rows.append({"id": f"x-{lang}-{i}", "pair": f"x-{i}", "lang": lang, "reference": s})
    ds = tmp_path / "gated"
    ds.mkdir()
    (ds / "flores-plus-devtest-v1.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    out = tmp_path / "tables"
    rc = cli.main(
        ["--out-dir", str(out), "--datasets-dir", str(ds), "--n-resamples", "50"],
        tokenizers=_specs(),
    )
    assert rc == 0
    with (out / "35.csv").open(encoding="utf-8") as fh:
        got = list(csv.DictReader(fh))
    assert len(got) == 2 and got[0]["tokenizer_id"] == "fake"
    md = (out / "35.md").read_text(encoding="utf-8")
    assert "tokens_per_word_all" in md
    # no sentence text leaks into the committed outputs
    assert "casas" not in md and "casas" not in (out / "35.csv").read_text(encoding="utf-8")


def test_cli_rejects_wrong_row_count(tmp_path, capsys):
    import json

    cli = _load_cli()
    rows = [
        {"id": f"x-{lang}-{i}", "pair": f"x-{i}", "lang": lang, "reference": "hola"}
        for lang in ("es", "en")
        for i in range(3)
    ]
    ds = tmp_path / "gated"
    ds.mkdir()
    (ds / "flores-plus-devtest-v1.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    rc = cli.main(["--out-dir", str(tmp_path / "t"), "--datasets-dir", str(ds)])
    assert rc == 1
    assert "expected 1012" in capsys.readouterr().err
    assert not (tmp_path / "t" / "35.csv").exists()


def test_cli_rejects_unpaired_ids(tmp_path, capsys):
    import json

    cli = _load_cli()
    cli.FLORES_DEVTEST_SENTENCES = 2
    rows = [{"id": "a", "pair": f"x-{i}", "lang": "es", "reference": "hola"} for i in range(2)] + [
        {"id": "b", "pair": f"y-{i}", "lang": "en", "reference": "hi"} for i in range(2)
    ]
    ds = tmp_path / "gated"
    ds.mkdir()
    (ds / "flores-plus-devtest-v1.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    assert cli.main(["--out-dir", str(tmp_path / "t"), "--datasets-dir", str(ds)]) == 1
    assert "pair ids differ" in capsys.readouterr().err
