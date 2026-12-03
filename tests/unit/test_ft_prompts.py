"""Training prompt set (`training.prompts`): GSM8K-es content alignment, math and general screens,
the evaluation-overlap ban over every MGSM and FLORES+ split, duplicate groups and the split,
the pilot subset, and the written DatasetItem file. No network, no fastText model."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from dllm_planners.data.io import read_dataset
from dllm_planners.training import prompts as P
from tests.support.fake_identifier import FakeIdentifier

ID = FakeIdentifier.by_words()

CLEAN = P.MathRow(
    idx=0,
    q_es="Ana tiene 3 huevos y luego compra 4 huevos más en la tienda. ¿Cuántos huevos tiene hoy?",
    a_es="3 + 4 = <<3+4=7>>7 #### 7",
    q_en="Ana has 3 eggs and then buys 4 more eggs in the shop. How many eggs does she have today?",
    a_en="3 + 4 = <<3+4=7>>7\n#### 7",
)


def _row(**changes) -> P.MathRow:
    fields = {k: getattr(CLEAN, k) for k in ("idx", "q_es", "a_es", "q_en", "a_en")}
    fields.update(changes)
    return P.MathRow(**fields)


# ---------------------------------------------------------------- numbers and alignment


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1.000 pesos", ["1000"]),  # Spanish thousands
        ("2,5 litros", ["2.5"]),  # Spanish decimal
        ("1,000 dollars", ["1000"]),  # English thousands
        ("$3.50 each", ["3.5"]),  # English decimal, currency sign ignored
        ("20,000 y 1.250.000", ["20000", "1250000"]),  # grouping with several groups
        ("1,250.75 o 1.250,75", ["1250.75", "1250.75"]),  # both full conventions
        ("0,125 y 0.125", ["0.125", "0.125"]),  # a leading 0 is never a thousands group
        ("50% de descuento", ["50"]),  # percent sign ignored
        ("a las 3:30", ["3", "30"]),  # times: hours and minutes are two numbers
        ("1/2 taza", ["1", "2"]),  # fractions: two numbers
        ("cinco manzanas", []),  # number words do not count
        ("cuesta 5.", ["5"]),  # sentence-final dot is not a decimal
    ],
)
def test_numbers_normalisation(text, expected):
    assert sorted(P.numbers(text)) == sorted(expected)


def test_final_answer_takes_the_number_after_the_last_marker():
    assert P.final_answer("blah\n#### 1,080") == "1080"
    assert P.final_answer("#### 558 Nota: se mantiene igual el texto") == "558"
    assert P.final_answer("x #### 7 more #### 7 Also, note that 25 ...") == "7"
    assert P.final_answer("#### -3") == "-3"
    assert P.final_answer("no marker 5") is None


def _en(q: str, a: str) -> dict:
    return {"question": q, "answer": f"work\n#### {a}"}


def _es(q: str, a: str) -> dict:
    return {"question": q, "answer": f"trabajo #### {a}"}


def _shifted_fixture():
    en = [
        _en("Tom has 2 cats and 3 dogs.", "5"),  # 0
        _en("A box holds 12 pens; 4 are red.", "8"),  # 1
        _en("Sue reads 10 pages a day for 7 days.", "70"),  # 2: duplicated in es
        _en("Bob buys 6 apples at $1.50 each.", "9"),  # 3: same key as 4 (ambiguous)
        _en("Ann buys 6 pears at $1.50 each.", "9"),  # 4
        _en("Max runs 5 km on 1,000 days.", "5000"),  # 5
    ]
    es = [
        _es("Una caja tiene 12 lápices; 4 son rojos.", "8"),  # en 1, shifted by one
        _es("Max corre 5 km durante 1.000 días.", "5000"),  # en 5, Spanish thousands
        _es("Tom tiene 2 gatos y 3 perros.", "5"),  # en 0
        _es("Sue lee 10 páginas al día durante 7 días.", "70"),  # en 2
        _es("Sue lee 10 páginas por día, 7 días.", "70"),  # en 2 again: both dropped
        _es("Bob compra 6 manzanas a $1.50 cada una.", "9"),  # en 3 or 4: ambiguous
        _es("Lía tiene 99 globos.", "1"),  # no English row: unaligned
    ]
    return es, en


def test_strict_alignment_keeps_only_unique_keys_with_shifted_rows():
    es, en = _shifted_fixture()
    rows, stats = P.alignment(es, en, mode="strict")
    assert sorted((r.idx, r.q_es) for r in rows) == [
        (0, "Tom tiene 2 gatos y 3 perros."),
        (1, "Una caja tiene 12 lápices; 4 son rojos."),
        (5, "Max corre 5 km durante 1.000 días."),
    ]
    assert {r.idx: r.q_en for r in rows}[5] == "Max runs 5 km on 1,000 days."
    assert stats == Counter({"ambiguous": 3, "unaligned": 1})
    assert P.align_gsm8k(es, en, mode="strict") == rows
    with pytest.raises(ValueError, match="mode"):
        P.alignment(es, en, mode="window")


def test_ordered_alignment_resolves_ties_in_index_order_with_shifted_rows():
    es, en = _shifted_fixture()
    rows, stats = P.alignment(es, en)  # ordered is the default
    assert [(r.idx, r.q_es) for r in rows] == [
        (0, "Tom tiene 2 gatos y 3 perros."),
        (1, "Una caja tiene 12 lápices; 4 son rojos."),
        (2, "Sue lee 10 páginas al día durante 7 días."),  # m = 2 > k = 1: lowest es index
        (3, "Bob compra 6 manzanas a $1.50 cada una."),  # m = 1 < k = 2: lowest en index
        (5, "Max corre 5 km durante 1.000 días."),
    ]
    assert stats == Counter({"ambiguous": 1, "unaligned": 1, "tie_resolved": 2})
    assert P.align_gsm8k(es, en) == rows


def test_ordered_tie_break_cases():
    # one key (numbers 2 and 7, the given answer) per case
    def en_rows(answer, k):
        return [_en(f"English {'ABC'[j]}: 2 and 7.", answer) for j in range(k)]

    def es_rows(answer, m):
        return [_es(f"Español {'ABC'[i]}: 2 y 7.", answer) for i in range(m)]

    # m < k: the Spanish rows take the first English rows, in order
    rows, stats = P.alignment(es_rows("9", 2), en_rows("9", 3))
    assert [(r.idx, r.q_es) for r in rows] == [(0, "Español A: 2 y 7."), (1, "Español B: 2 y 7.")]
    assert stats == Counter({"tie_resolved": 2})
    # m = k: in order, never crossed
    rows, stats = P.alignment(es_rows("9", 3), en_rows("9", 3))
    assert [(r.idx, r.q_es[:9]) for r in rows] == [
        (0, "Español A"),
        (1, "Español B"),
        (2, "Español C"),
    ]
    assert stats == Counter({"tie_resolved": 3})
    # m > k: the excess Spanish rows (highest indices) are ambiguous
    rows, stats = P.alignment(es_rows("9", 3), en_rows("9", 1))
    assert [(r.idx, r.q_es) for r in rows] == [(0, "Español A: 2 y 7.")]
    assert stats == Counter({"tie_resolved": 1, "ambiguous": 2})
    # identical Spanish texts collapse to the lowest index before pairing; no tie after that
    same = [_es("Igual: 2 y 7.", "9"), _es("Otra: 2 y 7.", "4"), _es(" Igual: 2 y 7.", "9")]
    rows, stats = P.alignment(same, en_rows("9", 1))
    assert [(r.idx, r.q_es) for r in rows] == [(0, "Igual: 2 y 7.")]
    assert stats == Counter({"duplicate_es": 1, "unaligned": 1})
    # strict mode drops every tie (the old behaviour)
    rows, stats = P.alignment(es_rows("9", 2), en_rows("9", 3), mode="strict")
    assert rows == [] and stats == Counter({"ambiguous": 2})
    rows, stats = P.alignment(same, en_rows("9", 1), mode="strict")
    assert rows == [] and stats == Counter({"ambiguous": 2, "unaligned": 1})


def test_align_and_screen_math_reasons():
    assert P.screen_math(CLEAN, identifier=ID) is None
    cases = {
        "answer_mismatch": _row(a_es="3 + 4 = 8 #### 8"),
        "numbers_mismatch": _row(q_es=CLEAN.q_es.replace("4 huevos", "5 huevos")),
        "embedded_solution": _row(q_es=CLEAN.q_es + " ####"),
        "too_long": _row(q_es=CLEAN.q_es + " y la casa" * 30),  # > max_ratio x the English
        "not_spanish": _row(q_es=CLEAN.q_en),
    }
    for reason, row in cases.items():
        assert P.screen_math(row, identifier=ID) == reason, reason
    for marker in ("<<", ">>"):
        assert P.screen_math(_row(q_es=CLEAN.q_es + f" {marker}"), identifier=ID) == (
            "embedded_solution"
        )
    # the absolute cap applies even when the English is just as long
    long_en = _row(q_es=CLEAN.q_es + " y la casa" * 30, q_en=CLEAN.q_en + " and the house" * 30)
    assert P.screen_math(long_en, identifier=ID) is None
    assert P.screen_math(long_en, identifier=ID, max_chars=200) == "too_long"
    # the order is the brief's: an answer mismatch wins over everything after it
    assert P.screen_math(_row(a_es="#### 8", q_es=CLEAN.q_en + " ####"), identifier=ID) == (
        "answer_mismatch"
    )


def test_embedded_solution_catches_prose():
    row = _row(
        q_es="Juan compró 5 lápices y 7 gomas en la tienda. ¿Cuántos? La respuesta es 12",
        a_es="#### 12",
        q_en="John bought 5 pencils and 7 erasers, 12 in total, in the shop. How many?",
        a_en="#### 12",
    )
    assert P.screen_math(row, identifier=ID) == "embedded_solution"
    for prose in (
        "Respuesta: 12",
        "Solución: sumar",
        "the answer is 12",
        "LA RESPUESTA FINAL ES 3",
    ):
        assert P.SOLUTION_RE.search(prose), prose
    for question in ("¿Cuál es la respuesta correcta?", "¿Cuántas respuestas dio Ana?"):
        assert not P.SOLUTION_RE.search(question), question


# ---------------------------------------------------------------- general prompts and overlap

MGSM_CORE = "Janet tiene patos que ponen dieciséis huevos por día y ella come tres en el desayuno"
MGSM_PILOT = "Un mago tiene una caja con veinte conejos blancos y regala la mitad a sus vecinos"
FLORES_DEV = (
    "El lunes los científicos de la escuela de medicina anunciaron un nuevo método de diagnóstico"
)
FLORES_DEVTEST = "La ciudad de Buenos Aires es la capital de la república y la más poblada del país"


def _eval_sources():
    mgsm = {"es": [MGSM_CORE, MGSM_PILOT], "en": ["Janet's ducks lay eggs", "A magician box"]}
    flores = {
        "dev": {"es": [FLORES_DEV], "en": ["On Monday scientists announced a method"]},
        "devtest": {"es": [FLORES_DEVTEST], "en": ["Buenos Aires is the capital"]},
    }
    return mgsm, flores


def test_overlap_eval_uses_every_banned_split():
    mgsm, flores = _eval_sources()
    banned = P.eval_banned_ngrams(mgsm, flores, mgsm_n=2)
    only_pilot = f"Escribe un cuento corto donde {MGSM_PILOT.lower()} en la plaza del pueblo"
    only_dev = f"Traduce y comenta la noticia: {FLORES_DEV}."
    clean = "Escribe un poema sobre el mar y la luna para un niño que tiene miedo de la noche"
    assert P.screen_general(only_pilot, identifier=ID, banned=banned) == "overlap_eval"
    assert P.screen_general(only_dev, identifier=ID, banned=banned) == "overlap_eval"
    assert P.screen_general(clean, identifier=ID, banned=banned) is None
    # dropping a split loses the overlap: the full set of splits is what keeps it out
    partial = P.banned_ngrams(mgsm["es"][:1], flores["devtest"]["es"])
    assert P.screen_general(only_pilot, identifier=ID, banned=partial) is None
    assert P.screen_general(only_dev, identifier=ID, banned=partial) is None
    # an incomplete source set is refused, not silently screened against
    with pytest.raises(ValueError, match="dev"):
        P.eval_banned_ngrams(mgsm, {"devtest": flores["devtest"]}, mgsm_n=2)
    with pytest.raises(ValueError, match="MGSM"):
        P.eval_banned_ngrams({"es": mgsm["es"][:1], "en": mgsm["en"]}, flores, mgsm_n=2)


def test_short_eval_sentence_embedded_in_a_longer_prompt_is_overlap():
    short_en = "No one was inside the apartment."  # 6 words: shorter than one 8-gram
    short_es = "Él dijo que construyó un timbre wifi."  # 7 words
    mgsm, flores = _eval_sources()
    flores = {
        "dev": {"es": flores["dev"]["es"], "en": [*flores["dev"]["en"], short_en]},
        "devtest": {"es": [*flores["devtest"]["es"], short_es], "en": flores["devtest"]["en"]},
    }
    banned = P.eval_banned_ngrams(mgsm, flores, mgsm_n=2)
    for prompt in (
        f"Traduce al español la frase siguiente, por favor: {short_en}",
        f"Explica qué quiso decir en la entrevista cuando {short_es.lower()} y por qué",
    ):
        assert P.screen_general(prompt, identifier=ID, banned=banned) == "overlap_eval", prompt
    # a prompt sharing only part of the short sentence passes
    partial = (
        "Explica qué quiso decir en la entrevista cuando dijo que construyó una casa en el pueblo"
    )
    assert P.screen_general(partial, identifier=ID, banned=banned) is None


def test_screen_general_reasons_and_prompt_format():
    assert P.bactrian_prompt("Resume el texto.", "") == "Resume el texto."
    assert (
        P.bactrian_prompt(" Resume el texto. ", " Hola mundo ") == "Resume el texto.\n\nHola mundo"
    )
    banned: set[tuple[str, ...]] = set()
    spanish = "Explica por qué el cielo es azul y la luna tiene fases en la noche"
    assert P.screen_general(spanish, identifier=ID, banned=banned) is None
    assert P.screen_general(spanish * 40, identifier=ID, banned=banned) == "too_long"
    english = "Explain why the sky is blue and the moon has phases in the night"
    assert P.screen_general(english, identifier=ID, banned=banned) == "not_spanish"


def test_norm_words_and_ngrams():
    assert P.norm_words("¡Él CORRIÓ, rápido!  3,5 km") == ["el", "corrio", "rapido", "3", "5", "km"]
    words = "a b c d e f g h i".split()
    assert list(P.ngrams(words, n=8)) == [tuple(words[:8]), tuple(words[1:])]
    assert list(P.ngrams(["a", "b"], n=8)) == [("a", "b")]  # short texts are one n-gram
    assert list(P.ngrams([], n=8)) == []


# ---------------------------------------------------------------- groups, split, pilot


def test_dedup_then_split_keeps_groups_together_and_is_seeded():
    texts = [f"Pregunta número {i} sobre el tema" for i in range(40)]
    texts += ["PREGUNTA número 3, sobre el tema!", "Pregunta numero 3 sobre el tema"]  # dups of 3
    groups = P.dedup_groups(texts)
    assert groups[40] == groups[41] == groups[3]
    assert len(set(groups)) == 40
    ids = [f"t-{i}" for i in range(len(texts))]
    split = P.split_by_group(ids, groups, val_frac=0.25, seed=0)
    assert set(split.values()) == {"train", "val"}
    by_group: dict[int, set[str]] = {}
    for i, g in zip(ids, groups, strict=True):
        by_group.setdefault(g, set()).add(split[i])
    assert all(len(s) == 1 for s in by_group.values())
    n_val = sum(v == "val" for v in split.values())
    assert 0.2 * len(ids) <= n_val <= 0.3 * len(ids)
    assert P.split_by_group(ids, groups, val_frac=0.25, seed=0) == split
    assert P.split_by_group(ids, groups, val_frac=0.25, seed=1) != split


def _grouped_items(seed: int = 0):
    """Items built the way `build_prompts` builds them: texts with many duplicates, groups from
    `dedup_groups`, splits from `split_by_group`."""
    rng = random.Random(seed)
    texts, sources = [], []
    for k in range(400):  # 400 distinct texts, each repeated 1-5 times (varied case/punctuation)
        source = P.SOURCE_GSM if k < 240 else P.SOURCE_BX
        for r in range(rng.randint(1, 5)):
            base = f"Texto de la pregunta número {k}"
            texts.append(base.upper() + "!" if r % 2 else base)
            sources.append(source)
    ids = [f"{'gsm' if s == P.SOURCE_GSM else 'bx'}-{i}" for i, s in enumerate(sources)]
    groups = P.dedup_groups(texts)
    split = P.split_by_group(ids, groups, val_frac=0.2, seed=seed)
    items = [
        P.make_item(i, t, source=s, split=split[i], answer="1" if s == P.SOURCE_GSM else None)
        for i, t, s in zip(ids, texts, sources, strict=True)
    ]
    return items, dict(zip(ids, groups, strict=True))


def test_pilot_train_and_val_groups_are_disjoint():
    items, group_of = _grouped_items()
    assert max(Counter(group_of.values()).values()) > 1  # the fixture has real duplicate groups
    pilot = P.pilot_subset(items, n_train=300, n_val=60, seed=0)
    train = [i for i in pilot if i.tags[1] == "train"]
    val = [i for i in pilot if i.tags[1] == "val"]
    assert (len(train), len(val)) == (300, 60)
    assert not {group_of[i.id] for i in train} & {group_of[i.id] for i in val}
    # negative control: the same draw sizes from splits that ignore groups do straddle groups,
    # so the assertion above can fail
    shuffled = random.Random(0).sample(items, len(items))
    naive_train, naive_val = shuffled[:300], shuffled[300:360]
    assert {group_of[i.id] for i in naive_train} & {group_of[i.id] for i in naive_val}
    # proportional by source within each split, from the split's own shares
    for split, chosen, n in (("train", train, 300), ("val", val, 60)):
        pool = Counter(i.tags[0] for i in items if i.tags[1] == split)
        got = Counter(i.tags[0] for i in chosen)
        for source in pool:
            assert abs(got[source] - n * pool[source] / sum(pool.values())) < 1
    assert {i.id for i in pilot} <= {i.id for i in items}
    assert P.pilot_subset(items, n_train=300, n_val=60, seed=0) == pilot
    with pytest.raises(ValueError, match="val"):
        P.pilot_subset(items, n_train=300, n_val=10_000, seed=0)


def test_prompts_written_as_valid_dataset_items(tmp_path):
    en = [
        _en("Ana has 3 eggs and then buys 4 more eggs in the shop. How many eggs?", "7"),
        _en("Tom has 2 cats and 3 dogs in the house. How many pets?", "5"),
    ]
    es = [
        _es("Tom tiene 2 gatos y 3 perros en la casa. ¿Cuántas mascotas tiene?", "5"),
        _es("Ana tiene 3 huevos y luego compra 4 huevos más en la tienda. ¿Cuántos?", "7"),
    ]
    bx = [
        {"instruction": "Explica por qué el cielo es azul en un día de sol", "input": ""},
        {"instruction": "Explain why the sky is blue on a sunny day", "input": ""},  # not_spanish
        {"instruction": "Escribe un poema sobre la casa", "input": "La casa es muy grande"},
        {"instruction": "Resume la noticia de hoy para un niño", "input": FLORES_DEV},
    ]
    mgsm, flores = _eval_sources()
    banned = P.eval_banned_ngrams(mgsm, flores, mgsm_n=2)
    items, counts = P.build_prompts(
        es, en, bx, banned=banned, identifier=ID, n_general=10, val_frac=0.25, seed=0
    )
    path = tmp_path / "prompts-v1.jsonl"
    P.write_items(items, path)
    read, sha = read_dataset(path)
    assert sha == P.dataset_sha256(items)
    assert {i.id for i in read} == {"gsm-0", "gsm-1", "bx-0", "bx-2"}
    for item in read:
        assert item.chat is True and item.lang == "es"
        assert item.tags[0] in (P.SOURCE_GSM, P.SOURCE_BX) and item.tags[1] in ("train", "val")
        if item.tags[0] == P.SOURCE_GSM:
            assert item.answer == {"gsm-0": "7", "gsm-1": "5"}[item.id]
            assert item.license == "MIT"
        else:
            assert item.answer is None and item.license == "CC-BY-NC-4.0"
    assert {i.id: i.text for i in read}[
        "bx-2"
    ] == "Escribe un poema sobre la casa\n\nLa casa es muy grande"
    gsm, general = counts["by_source"][P.SOURCE_GSM], counts["by_source"][P.SOURCE_BX]
    assert gsm["rows"] == 2 and gsm["kept"] == 2 and sum(gsm["dropped"].values()) == 0
    # fewer survivors than requested: every row is examined and the shortfall is recorded
    assert general["kept"] == 2 and general["requested"] == 10
    assert general["dropped"] == {"not_spanish": 1, "overlap_eval": 1}
    assert general["examined"] == 4
    assert counts["n_items"] == 4
    assert sum(counts["splits"][s][src] for s in ("train", "val") for src in counts["sources"]) == 4
