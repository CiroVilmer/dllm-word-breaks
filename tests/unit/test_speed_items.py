"""`select_speed_items`: per-language item selection of the speed scripts (checkpoint 0 smoke)."""

import pytest

from dllm_planners.speed.batching import canonical_batches, select_speed_items
from tests.support.speed_items import synthetic_items

ITEMS = synthetic_items(50)  # 50 es + 50 en, as the MGSM pilot file


def test_lang_filter_gives_all_items_of_that_language():
    got = select_speed_items(ITEMS, lang="es", limit=None)
    assert len(got) == 50 and {i.lang for i in got} == {"es"}


def test_limit_is_nested_in_the_full_language_set():
    full = select_speed_items(ITEMS, lang="es", limit=50)
    got = select_speed_items(ITEMS, lang="es", limit=48)
    assert len(got) == 48 and {i.lang for i in got} == {"es"}
    assert {i.id for i in got} <= {i.id for i in full}
    assert [i.id for i in got] == sorted(i.id for i in full)[:48]  # the first 48 ids


def test_es_and_en_48_sets_share_pair_ids():
    es = select_speed_items(ITEMS, lang="es", limit=48)
    en = select_speed_items(ITEMS, lang="en", limit=48)
    assert {i.pair for i in es} == {i.pair for i in en} and len(es) == 48


@pytest.mark.parametrize("batch, n_batches", [(1, 48), (8, 6), (16, 3)])
def test_canonical_batches_are_full_and_never_mix_languages(batch, n_batches):
    for lang in ("es", "en"):
        got = select_speed_items(ITEMS, lang=lang, limit=48, require_full_batch=batch)
        lens = {i.id: 3 + (n * 7) % 11 for n, i in enumerate(got)}
        batches = canonical_batches(lens, batch)
        assert len(batches) == n_batches and all(len(b) == batch for b in batches)
        by_id = {i.id: i.lang for i in got}
        assert all({by_id[i] for i in b} == {lang} for b in batches)


def test_require_full_batch_refuses_a_short_last_batch():
    for batch in (8, 16):
        with pytest.raises(ValueError, match="multiple of batch"):
            select_speed_items(ITEMS, lang="es", limit=None, require_full_batch=batch)  # 50 items
    assert len(select_speed_items(ITEMS, lang="es", limit=48, require_full_batch=16)) == 48
    assert len(select_speed_items(ITEMS, lang="es", limit=48, require_full_batch=8)) == 48
    assert len(select_speed_items(ITEMS, lang="es", limit=None, require_full_batch=1)) == 50


def test_without_lang_a_limit_on_the_mixed_file_alternates_languages():
    """Why the filter exists: no `lang` keeps today's round-robin, 24 es + 24 en, which
    `canonical_batches` would then sort into mixed-language batches."""
    got = select_speed_items(ITEMS, lang=None, limit=48)
    assert sorted(i.lang for i in got).count("es") == 24
    assert sorted(i.lang for i in got).count("en") == 24


def test_unknown_language_is_an_error():
    with pytest.raises(ValueError, match="no item has lang 'fr'"):
        select_speed_items(ITEMS, lang="fr", limit=None)
    with pytest.raises(ValueError, match="no item has lang 'en'"):
        select_speed_items(synthetic_items(5, langs=("es",)), lang="en", limit=None)
