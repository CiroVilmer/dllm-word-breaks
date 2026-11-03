"""`grammar@1`: LanguageTool matches of the per-language category sets per 100 words, with a
fake checker (no Java, no LanguageTool server)."""

import zipfile

import pytest

from dllm_planners.metrics import grammar, languagetool
from tests.support.fake_checker import FakeChecker, match
from tests.support.word_traces import make_manifest, make_result, toks

WORDS = "Los niños juega en el parque con su perros".split()


def test_counts_the_per_language_categories_per_100_words():
    checker = FakeChecker(
        {
            "es": [
                match("AGREEMENT_VERBS_X", "AGREEMENT_VERBS", 10, 5),
                match("ES_GRAMMAR_X", "GRAMMAR", 10, 5),
                match("MORFOLOGIK_RULE_ES", "TYPOS", 0, 3),
                match("ES_CONFUSED", "CONFUSED_WORDS", 31, 3),
            ]
        }
    )
    result = make_result(toks(*WORDS))
    (row,) = grammar.score_sample(result, make_manifest("r1"), lang="es", checker=checker)
    assert row["scorer"] == grammar.SCORER and row["kind"] == "sample"
    # es (primary, per_language): GRAMMAR + AGREEMENT_* + CONFUSIONS*; CONFUSED_WORDS is not one
    assert row["n_words"] == 9 and row["n_matches"] == 4 and row["n_counted"] == 2
    assert row["counted_per_100_words"] == pytest.approx(200 / 9)
    assert row["category_set"] == "per_language"
    assert row["counted_categories"] == [
        "AGREEMENT_NOUNS",
        "AGREEMENT_VERBS",
        "CONFUSIONS",
        "CONFUSIONS2",
        "GRAMMAR",
    ]
    # the literal set (GRAMMAR + CONFUSED_WORDS) is counted too
    assert row["counted_by_set"] == {"per_language": 2, "literal": 2}
    assert row["category_counts"] == {
        "AGREEMENT_VERBS": 1,
        "CONFUSED_WORDS": 1,
        "GRAMMAR": 1,
        "TYPOS": 1,
    }
    assert [m["counted"] for m in row["matches"]] == [True, True, False, False]
    first = row["matches"][0]
    assert first["rule_id"] == "AGREEMENT_VERBS_X" and first["text"] == "juega"
    assert row["lt_version"] == "fake" and row["lt_language"] == "es"


def test_text_is_cut_at_the_stop_token_before_checking():
    checker = FakeChecker({})
    result = make_result(toks(*WORDS), after_stop=[(" basura", 50)])
    grammar.score_sample(result, make_manifest("r1"), lang="es", checker=checker)
    assert checker.calls == [(" ".join(WORDS), "es")]


def test_empty_output_is_not_sent_to_the_checker():
    checker = FakeChecker({})
    result = make_result(toks(" "))
    (row,) = grammar.score_sample(result, make_manifest("r1"), lang="en", checker=checker)
    assert checker.calls == [] and row["n_matches"] == 0
    assert row["n_words"] == 0 and row["counted_per_100_words"] is None


def test_missing_or_unsupported_language_is_an_error():
    result = make_result(toks(*WORDS))
    with pytest.raises(ValueError, match="language"):
        grammar.score_sample(result, make_manifest("r1"), lang=None, checker=FakeChecker({}))
    with pytest.raises(ValueError, match="language"):
        grammar.score_sample(result, make_manifest("r1"), lang="pt", checker=FakeChecker({}))


def test_language_codes_sent_to_languagetool():
    assert languagetool.LT_LANG == {"es": "es", "en": "en-US"}


@pytest.mark.parametrize(
    ("text", "major"),
    [
        ('openjdk version "17.0.12" 2024-07-16\nOpenJDK Runtime Environment', 17),
        ('java version "1.8.0_401"\nJava(TM) SE Runtime', 8),
        ('openjdk version "21" 2023-09-19', 21),
        ("openjdk 22.0.1 2024-04-16", 22),
        ("garbage", None),
    ],
)
def test_java_major_version_parsing(text, major):
    assert languagetool.parse_java_major(text) == major


def test_java_status_without_java(monkeypatch):
    monkeypatch.setattr(languagetool.shutil, "which", lambda name: None)
    ok, reason = languagetool.java_status()
    assert not ok and "no `java`" in reason


def test_fetch_checks_the_zip_hash_and_extracts_only_the_pinned_folder(tmp_path, monkeypatch):
    payload = tmp_path / "lt.zip"
    with zipfile.ZipFile(payload, "w") as zf:
        zf.writestr(f"LanguageTool-{languagetool.LT_VERSION}/languagetool-server.jar", b"jar")
    data = payload.read_bytes()
    import hashlib

    monkeypatch.setattr(languagetool, "LT_SHA256", hashlib.sha256(data).hexdigest())
    dest = tmp_path / "cache"
    out = languagetool.fetch(dest, opener=lambda url: [data], log=lambda m: None)
    assert out == dest / f"LanguageTool-{languagetool.LT_VERSION}"
    assert (out / "languagetool-server.jar").read_bytes() == b"jar"
    assert languagetool.installed(dest)
    # a second fetch reuses the folder
    assert languagetool.fetch(dest, opener=lambda url: [b"never"], log=lambda m: None) == out


def test_fetch_refuses_a_bad_hash_and_a_zip_with_unsafe_paths(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="sha256"):
        languagetool.fetch(tmp_path / "c1", opener=lambda url: [b"nope"], log=lambda m: None)
    payload = tmp_path / "evil.zip"
    with zipfile.ZipFile(payload, "w") as zf:
        zf.writestr("../evil.txt", b"x")
    data = payload.read_bytes()
    import hashlib

    monkeypatch.setattr(languagetool, "LT_SHA256", hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError, match="unsafe"):
        languagetool.fetch(tmp_path / "c2", opener=lambda url: [data], log=lambda m: None)
    assert not (tmp_path / "evil.txt").exists()


def test_a_server_that_does_not_start_is_an_oserror(tmp_path, monkeypatch):
    import language_tool_python

    def boom(*args, **kwargs):
        raise language_tool_python.exceptions.ServerError("exited early")

    monkeypatch.setattr(languagetool, "installed", lambda dest: True)
    monkeypatch.setattr(languagetool, "java_status", lambda: (True, "Java 17"))
    monkeypatch.setattr(languagetool, "package_version", lambda: languagetool.LT_PACKAGE_VERSION)
    monkeypatch.setattr(languagetool, "verify_release", lambda dest: None)
    monkeypatch.setattr(languagetool, "java_version", lambda: (17, "openjdk 17"))
    monkeypatch.delenv("LTP_JAR_DIR_PATH", raising=False)
    monkeypatch.setenv("LTP_PATH", str(tmp_path))  # restored after the test
    monkeypatch.setattr(language_tool_python, "LanguageTool", boom)
    with pytest.raises(OSError, match="did not start: exited early"):
        languagetool.LanguageToolChecker(tmp_path).check("text", "en")


def test_without_java_the_checker_fails_with_the_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(languagetool, "installed", lambda dest: True)
    monkeypatch.setattr(languagetool, "java_status", lambda: (False, "no `java` on the PATH"))
    with pytest.raises(OSError, match="no `java`"):
        languagetool.LanguageToolChecker(tmp_path).check("text", "es")


def test_a_folder_without_a_stamp_is_refused(tmp_path):
    (languagetool.release_dir(tmp_path)).mkdir(parents=True)
    (languagetool.release_dir(tmp_path) / "languagetool-server.jar").write_bytes(b"jar")
    assert not languagetool.installed(tmp_path)
    with pytest.raises(ValueError, match="without a stamp"):
        languagetool.fetch(tmp_path, opener=lambda url: [b"never"], log=lambda m: None)


def test_categories_can_be_switched_when_scoring():
    checker = FakeChecker(
        {"es": [match("A", "AGREEMENT_VERBS", 10, 5), match("G", "GRAMMAR", 0, 3)]}
    )
    result = make_result(toks(*WORDS))
    (row,) = grammar.score_sample(
        result,
        make_manifest("r1"),
        lang="es",
        checker=checker,
        categories=grammar.CATEGORY_SETS["literal"],
    )
    assert row["n_counted"] == 1 and row["counted_categories"] == ["CONFUSED_WORDS", "GRAMMAR"]
    assert row["category_set"] == "custom"


def test_english_per_language_set_is_grammar_and_confused_words():
    assert grammar.CATEGORY_SETS["per_language"]["en"] == {"GRAMMAR", "CONFUSED_WORDS"}
    assert grammar.COUNTED_CATEGORIES is grammar.CATEGORY_SETS[grammar.PRIMARY_SET]


def test_special_token_strings_are_blanked_before_checking():
    checker = FakeChecker({})
    tokens = toks(*WORDS) + [("<|endoftext|>", 20)]
    grammar.score_sample(make_result(tokens), make_manifest("r1"), lang="es", checker=checker)
    ((text, _),) = checker.calls
    assert "<|endoftext|>" not in text and text.rstrip() == " ".join(WORDS)
    assert len(text) == len(" ".join(WORDS)) + len("<|endoftext|>")  # offsets preserved
