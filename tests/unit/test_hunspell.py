"""Hunspell dictionary fetch and checks (fake downloads), and a few real lookups when the pinned
dictionaries are in the local cache (`scripts/fetch_dictionaries.py`; skipped otherwise, tests
never download)."""

import hashlib

import pytest

from dllm_planners.metrics import hunspell


def test_every_dictionary_has_a_pinned_hash_and_a_url():
    names = hunspell.files_of(("es", "en"))
    assert len(names) == 48 and "es_UY.aff" not in names
    others = hunspell.files_of(("de", "fr", "ru", "bn", "sw", "te"))
    # bn_BD does not load in spylls 0.1.7 (module doc): Bengali has no Hunspell dictionary
    assert len(others) == 10 and not any(n.startswith("bn_") for n in others)
    assert set(names) | set(others) == set(hunspell.SHA256)
    assert set(hunspell.LANG_DICTS) == {"es", "en", "de", "fr", "ru", "bn", "sw", "te"}
    assert hunspell.file_url("es_AR.aff").endswith(f"{hunspell.DICT_COMMIT}/es/es_AR.aff")
    assert hunspell.file_url("en_GB.dic").endswith("/en/en_GB.dic")
    assert hunspell.file_url("de_DE_frami.dic").endswith("/de/de_DE_frami.dic")
    assert hunspell.file_url("fr.aff").endswith("/fr_FR/dictionaries/fr.aff")
    for name in ("ru_RU", "sw_TZ", "te_IN"):
        assert hunspell.file_url(f"{name}.dic").endswith(f"/{name}/{name}.dic")


def test_fetch_checks_the_hash_and_keeps_nothing_on_a_mismatch(tmp_path, monkeypatch):
    data = b"SET UTF-8\n"
    monkeypatch.setattr(hunspell, "LANG_DICTS", {"en": ("en_US",)})
    monkeypatch.setitem(hunspell.SHA256, "en_US.aff", hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(hunspell.SHA256, "en_US.dic", hashlib.sha256(b"1\nword\n").hexdigest())
    served = {"en_US.aff": data, "en_US.dic": b"1\nword\n"}
    paths = hunspell.fetch(
        tmp_path, ["en"], opener=lambda url: served[url.rsplit("/", 1)[1]], log=lambda m: None
    )
    assert [p.name for p in paths] == ["en_US.aff", "en_US.dic"]
    # a tampered file in the cache is caught
    (tmp_path / "en_US.dic").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256"):
        hunspell.fetch(tmp_path, ["en"], opener=lambda url: b"", log=lambda m: None)
    # a bad download is not kept
    bad = tmp_path / "other"
    with pytest.raises(ValueError, match="sha256"):
        hunspell.fetch(bad, ["en"], opener=lambda url: b"bad", log=lambda m: None)
    assert not any(bad.iterdir())


def test_missing_dictionaries_name_the_fetch_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_dictionaries"):
        hunspell.load_dictionaries("en", tmp_path)


def _cached() -> bool:
    return all((hunspell.DEFAULT_DICT_DIR / n).is_file() for n in hunspell.files_of(["es", "en"]))


@pytest.mark.skipif(not _cached(), reason="Hunspell dictionaries not fetched")
def test_real_lookups():
    from dllm_planners.metrics.broken_words_v2 import HunspellLexicon, in_hunspell

    lex = HunspellLexicon()
    for word in ("fotosíntesis", "posiciones", "económico", "computadora", "ordenador"):
        assert in_hunspell(lex, word, "es"), word
    for word in ("económ", "golaro", "dioxide"):
        assert not in_hunspell(lex, word, "es"), word
    for word in ("dioxide", "don’t", "children's", "colour", "color", "English"):
        assert in_hunspell(lex, word, "en"), word
    assert not in_hunspell(lex, "photosynthes", "en")
    assert "económico" in lex.prefix_words("es")
