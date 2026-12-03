"""The Spanish training prompt set (design §4, "Datos de entrenamiento"): GSM8K-train math prompts
in Spanish aligned to their English originals, plus Bactrian-X `es` general prompts, with the
screens that keep every evaluation item out of training and drop malformed rows, a duplicate-group
split into train / val, and a pilot subset. The AR mode answers these prompts later (Task 4).

Sources (revisions pinned in `REVISIONS` from HF metadata on 2026-12-02 [measured]):
- `Danielbrdz/gsm8k-ES` (MIT; its card: "translation of openai/gsm8k into Spanish ... made with
  Llama 3.3 70b"), 7,473 rows with `question` / `answer`, the answer ending in `#### N`;
- `openai/gsm8k` `main` train (MIT), 7,473 rows;
- `MBZUAI/Bactrian-X` `data/es.json.gz` (CC-BY-NC-4.0, accepted for this academic, non-commercial
  use of the prompts only; controller ruling 2026-12-02), 67,017 rows with `instruction`, `input`
  (None in 641 rows), `id`, `output` (unused).

**Math alignment is by content, not by index.** The design (§4) says "same index and same
answer". The data are not index-aligned [measured: 2026-12-02]: only 5,577 of the 7,473 rows share
the `####` answer at the same index; the Spanish file is the English one with shifted blocks
(28 offset changes, offsets from -1 to +46, e.g. es[45] is en[46]) and has 52 duplicate
questions. So `alignment` pairs each Spanish row with the unique English train row that has the
same final answer and the same multiset of numbers in the question, searched globally and
one-to-one (controller ruling 2026-12-02). The goal is unchanged: identity of origin with GSM8K
train (hence disjoint from MGSM, which is GSM8K test, by construction) plus number
correspondence. Ciro reviews this rule at the data freeze before S2.

**Numbers** (`numbers`, `final_answer`). Only digit numbers count, never number words. The
Spanish file mostly keeps the English conventions ("20,000", "2.5") [measured: 2026-12-02,
"D,DDD" 378 times in the Spanish questions vs 263 in the English], so one rule serves both
languages and resolves each token by its shape:
- a token is a run of digits joined by single `.` or `,` (`:` and `/` split: "3:30" is 3 and 30,
  "1/2" is 1 and 2); signs (`$`, `%`, `-`) are ignored, except a `-` right after `####`;
- `[1-9]d{0,2}(,ddd)+(.d+)?` is English grouping: "1,000" = 1000, "1,250.75" = 1250.75;
- `[1-9]d{0,2}(.ddd)+(,d+)?` is Spanish grouping: "1.000" = 1000, "1.250,75" = 1250.75;
- else one separator is a decimal point: "2,5" = "2.5" = 2.5, "$3.50" = 3.5, "0,125" = 0.125;
- anything else ("1.2.3") is read as separate integers, the same on both sides;
- values are canonical decimal strings ("3.50" -> "3.5", "1000").
So "2,500" is 2500 in both languages (strict Spanish would read 2.5): the shape rule follows what
the translation does. A sentence-final dot ("cuesta 5.") is not a decimal.

**Screens.** `screen_math` (order: answer_mismatch, numbers_mismatch, embedded_solution, too_long,
not_spanish) and `screen_general` (too_long, not_spanish, overlap_eval). Language: fastText
`lid.176` top-1 on the text joined into one line must be `es` with probability above
`language_fidelity.THRESHOLD`, the line rule of `language_fidelity@1`. Evaluation overlap:
8-grams of `norm_words` against all 250 MGSM test questions in es and en and the FLORES+ dev and
devtest sentences in es and en (`eval_banned_ngrams` refuses an incomplete source set). Math
prompts are not 8-gram screened: their disjointness from MGSM comes from the alignment, and an
8-gram check could not catch a second translation of the same English (design §4).

**Split and pilot.** Exact duplicates after `norm_words` form a group (`dedup_groups`); the 5 %
validation set is drawn by group (`split_by_group`), so a duplicate never straddles train and val.
The pilot (`pilot_subset`) takes train items only from the train split and val items only from
the val split, proportional by source.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from dllm_planners.data.benchmarks import REVISIONS as BENCH_REVISIONS
from dllm_planners.data.io import canonical_bytes, dataset_sha256
from dllm_planners.data.schema import DatasetItem
from dllm_planners.metrics.language_fidelity import THRESHOLD as LID_THRESHOLD
from dllm_planners.metrics.lid import Identifier

__all__ = ["dataset_sha256"]  # re-exported for callers that hash what `write_items` writes

GSM_ES = "Danielbrdz/gsm8k-ES"
GSM_EN = "openai/gsm8k"
BACTRIAN = "MBZUAI/Bactrian-X"
MGSM = "juletxara/mgsm"
FLORES = "openlanguagedata/flores_plus"

REVISIONS = {
    GSM_ES: "827d848323562c8066a71c9c8d49b6d52d8a90d2",  # head on 2026-12-02 (2025-02-17)
    GSM_EN: "740312add88f781978c0658806c59bc2815b9866",  # head on 2026-12-02 (2026-03-23)
    BACTRIAN: "3698480a001cb3f62c61c314d4acb181eb31e983",  # head on 2026-12-02 (2023-05-27)
    MGSM: BENCH_REVISIONS[MGSM],  # the evaluation's own pins
    FLORES: BENCH_REVISIONS[FLORES],
}
FILES = {
    GSM_ES: "gsm8k-ES.parquet",
    GSM_EN: "main/train-00000-of-00001.parquet",
    BACTRIAN: "data/es.json.gz",
}
MGSM_FILES = {lang: f"{lang}/test-00000-of-00001.parquet" for lang in ("es", "en")}
FLORES_FILES = {
    (split, lang): f"{split}/{code}.jsonl"
    for split in ("dev", "devtest")
    for lang, code in (("es", "spa_Latn"), ("en", "eng_Latn"))
}

SOURCE_GSM = "gsm8k-es"
SOURCE_BX = "bactrian-x"
SOURCES = (SOURCE_GSM, SOURCE_BX)
SOURCE_STRINGS = {
    SOURCE_GSM: (
        f"{GSM_ES}@{REVISIONS[GSM_ES]}:{FILES[GSM_ES]}+{GSM_EN}@{REVISIONS[GSM_EN]}:main/train"
    ),
    SOURCE_BX: f"{BACTRIAN}@{REVISIONS[BACTRIAN]}:{FILES[BACTRIAN]}",
}
LICENSES = {SOURCE_GSM: "MIT", SOURCE_BX: "CC-BY-NC-4.0"}
AUTHOR = "scripts/ft_data.py"

MGSM_N = 250  # test questions per language: the 200 core + 50 pilot pairs
EVAL_LANGS = ("es", "en")
FLORES_SPLITS = ("dev", "devtest")
FLORES_N = {"dev": 997, "devtest": 1012}  # sentences per language [measured: 2026-12-02]

NGRAM_N = 8
MAX_MATH_CHARS = 1200
MAX_RATIO = 2.0  # Spanish question chars / English question chars
MAX_GENERAL_CHARS = 2000
N_GENERAL = 5000
VAL_FRAC = 0.05
PILOT_TRAIN = 1200
PILOT_VAL = 100

ALIGN_REASONS = ("unaligned", "ambiguous")
MATH_REASONS = (
    "answer_mismatch",
    "numbers_mismatch",
    "embedded_solution",
    "too_long",
    "not_spanish",
)
GENERAL_REASONS = ("too_long", "not_spanish", "overlap_eval")

# Frozen 2026-12-02: answer cues that mark solution prose inside a question.
SOLUTION_RE = re.compile(
    r"\b(?:"
    r"la\s+respuesta\s+(?:final\s+|correcta\s+)?es\b"
    r"|respuesta(?:\s+final)?\s*:"
    r"|soluci[oó]n\s*:"
    r"|the\s+(?:final\s+|correct\s+)?answer\s+is\b"
    r"|answer\s*:"
    r"|solution\s*:"
    r")",
    re.IGNORECASE,
)
EMBEDDED_MARKERS = ("####", "<<", ">>")

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*")
_EN_GROUPED = re.compile(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?")
_ES_GROUPED = re.compile(r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?")
_DECIMAL = re.compile(r"\d+[.,]\d+")
_ANSWER = re.compile(r"\s*\$?\s*(-?)(\d+(?:[.,]\d+)*)")


# ---------------------------------------------------------------- numbers and alignment


def _canonical(value: str) -> str:
    text = format(Decimal(value).normalize(), "f")
    return "0" if text in ("-0", "0") else text


def _token_values(token: str) -> list[str]:
    if _EN_GROUPED.fullmatch(token):
        return [_canonical(token.replace(",", ""))]
    if _ES_GROUPED.fullmatch(token):
        return [_canonical(token.replace(".", "").replace(",", "."))]
    if _DECIMAL.fullmatch(token):
        return [_canonical(token.replace(",", "."))]
    return [_canonical(part) for part in re.split(r"[.,]", token)]


def numbers(text: str) -> list[str]:
    """The digit numbers of `text` as canonical decimal strings, in order (rules: module doc)."""
    return [value for token in _TOKEN.findall(text) for value in _token_values(token)]


def final_answer(answer: str) -> str | None:
    """The canonical number right after the last `####` (an optional `$` and `-` allowed), or
    None. Text after it (a translator's note) is ignored."""
    cut = answer.rfind("####")
    if cut < 0:
        return None
    match = _ANSWER.match(answer[cut + 4 :])
    if match is None:
        return None
    values = _token_values(match.group(2))
    if len(values) != 1:
        return None
    return _canonical(match.group(1) + values[0])


@dataclass(frozen=True)
class MathRow:
    idx: int  # the English (openai/gsm8k train) index
    q_es: str
    a_es: str
    q_en: str
    a_en: str


def _key(question: str, answer: str) -> tuple[str, tuple[str, ...]] | None:
    gold = final_answer(answer)
    return None if gold is None else (gold, tuple(sorted(numbers(question))))


def alignment(
    es_rows: Sequence[Mapping[str, str]], en_rows: Sequence[Mapping[str, str]]
) -> tuple[list[MathRow], Counter[str]]:
    """One-to-one content alignment (module doc): each Spanish row maps to the unique English row
    with its (final answer, number multiset). Dropped: `unaligned` (no English row, or no final
    answer), `ambiguous` (several English rows match, or several Spanish rows claim the same
    English row: all of them are dropped). Rows sorted by English index."""
    index: dict[tuple[str, tuple[str, ...]], list[int]] = {}
    for j, row in enumerate(en_rows):
        key = _key(row["question"], row["answer"])
        if key is not None:
            index.setdefault(key, []).append(j)
    drops: Counter[str] = Counter()
    claims: dict[int, list[int]] = {}
    for i, row in enumerate(es_rows):
        key = _key(row["question"], row["answer"])
        matches = index.get(key, []) if key is not None else []
        if not matches:
            drops["unaligned"] += 1
        elif len(matches) > 1:
            drops["ambiguous"] += 1
        else:
            claims.setdefault(matches[0], []).append(i)
    rows = []
    for j in sorted(claims):
        if len(claims[j]) > 1:
            drops["ambiguous"] += len(claims[j])
            continue
        es, en = es_rows[claims[j][0]], en_rows[j]
        rows.append(MathRow(j, es["question"], es["answer"], en["question"], en["answer"]))
    return rows, drops


def align_gsm8k(
    es_rows: Sequence[Mapping[str, str]], en_rows: Sequence[Mapping[str, str]]
) -> list[MathRow]:
    return alignment(es_rows, en_rows)[0]


# ---------------------------------------------------------------- screens


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _is_spanish(text: str, identifier: Identifier) -> bool:
    label, prob = identifier.predict(_one_line(text))
    return label == "es" and prob > LID_THRESHOLD


def screen_math(
    row: MathRow,
    *,
    identifier: Identifier,
    max_chars: int = MAX_MATH_CHARS,
    max_ratio: float = MAX_RATIO,
) -> str | None:
    """The first failing reason (order: `MATH_REASONS`), or None for a usable row."""
    gold = final_answer(row.a_en)
    if gold is None or final_answer(row.a_es) != gold:
        return "answer_mismatch"
    if Counter(numbers(row.q_es)) != Counter(numbers(row.q_en)):
        return "numbers_mismatch"
    if any(m in row.q_es for m in EMBEDDED_MARKERS) or SOLUTION_RE.search(row.q_es):
        return "embedded_solution"
    if len(row.q_es) > max_chars or len(row.q_es) > max_ratio * len(row.q_en):
        return "too_long"
    if not _is_spanish(row.q_es, identifier):
        return "not_spanish"
    return None


def bactrian_prompt(instruction: str, inp: str | None) -> str:
    """Instruction, then the input after a blank line when there is one (both stripped)."""
    instruction = (instruction or "").strip()
    inp = (inp or "").strip()
    return f"{instruction}\n\n{inp}" if inp else instruction


def norm_words(text: str) -> list[str]:
    """NFKD, accents dropped, casefolded, `\\w+` runs: "¡Él CORRIÓ, 3,5!" -> el corrio 3 5."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.findall(r"\w+", stripped.casefold())


def ngrams(words: Sequence[str], n: int = NGRAM_N) -> Iterator[tuple[str, ...]]:
    """Word n-grams; a non-empty text shorter than n is one n-gram (so an exact short match
    still counts)."""
    if 0 < len(words) < n:
        yield tuple(words)
        return
    for start in range(len(words) - n + 1):
        yield tuple(words[start : start + n])


def banned_ngrams(
    mgsm_questions: Iterable[str], flores_sentences: Iterable[str], n: int = NGRAM_N
) -> set[tuple[str, ...]]:
    banned: set[tuple[str, ...]] = set()
    for text in (*mgsm_questions, *flores_sentences):
        banned.update(ngrams(norm_words(text), n))
    return banned


def eval_banned_ngrams(
    mgsm: Mapping[str, Sequence[str]],
    flores: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    mgsm_n: int = MGSM_N,
    flores_n: Mapping[str, int] | None = None,
    n: int = NGRAM_N,
) -> set[tuple[str, ...]]:
    """`banned_ngrams` over every evaluation split: `mgsm[lang]` must hold all `mgsm_n` test
    questions for es and en, `flores[split][lang]` the dev and devtest sentences for es and en
    (exactly `flores_n[split]` when given). Raises on an incomplete set."""
    for lang in EVAL_LANGS:
        got = len(mgsm.get(lang, ()))
        if got != mgsm_n:
            raise ValueError(f"MGSM {lang}: {got} questions, expected all {mgsm_n}")
    for split in FLORES_SPLITS:
        for lang in EVAL_LANGS:
            got = len(flores.get(split, {}).get(lang, ()))
            want = None if flores_n is None else flores_n[split]
            if got == 0 or (want is not None and got != want):
                raise ValueError(
                    f"FLORES+ {split} {lang}: {got} sentences, expected {want or '>0'}"
                )
    mgsm_all = [q for lang in EVAL_LANGS for q in mgsm[lang]]
    flores_all = [s for split in FLORES_SPLITS for lang in EVAL_LANGS for s in flores[split][lang]]
    return banned_ngrams(mgsm_all, flores_all, n)


def screen_general(
    text: str,
    *,
    identifier: Identifier,
    banned: set[tuple[str, ...]],
    max_chars: int = MAX_GENERAL_CHARS,
    n: int = NGRAM_N,
) -> str | None:
    """The first failing reason (order: `GENERAL_REASONS`), or None."""
    if len(text) > max_chars:
        return "too_long"
    if not _is_spanish(text, identifier):
        return "not_spanish"
    if any(g in banned for g in ngrams(norm_words(text), n)):
        return "overlap_eval"
    return None


# ---------------------------------------------------------------- groups, split, pilot


def dedup_groups(texts: Sequence[str]) -> list[int]:
    """Group id per text: equal `norm_words` sequences share a group; ids in first-seen order."""
    ids: dict[tuple[str, ...], int] = {}
    return [ids.setdefault(tuple(norm_words(t)), len(ids)) for t in texts]


def split_by_group(
    ids: Sequence[str], groups: Sequence[int], *, val_frac: float = VAL_FRAC, seed: int = 0
) -> dict[str, str]:
    """`train` / `val` per id. Groups are shuffled with `random.Random(seed)` and taken into val
    until it holds round(val_frac x items) items or more; a group is never split."""
    if len(ids) != len(groups):
        raise ValueError("ids and groups differ in length")
    sizes = Counter(groups)
    order = sorted(sizes)
    random.Random(seed).shuffle(order)
    target = round(val_frac * len(ids))
    val: set[int] = set()
    count = 0
    for group in order:
        if count >= target:
            break
        val.add(group)
        count += sizes[group]
    return {i: ("val" if g in val else "train") for i, g in zip(ids, groups, strict=True)}


def _allocate(n: int, shares: Mapping[str, int]) -> dict[str, int]:
    """Largest-remainder split of n proportional to `shares` (ties by source name)."""
    total = sum(shares.values())
    exact = {k: n * v / total for k, v in shares.items()}
    out = {k: int(x) for k, x in exact.items()}
    rest = sorted(shares, key=lambda k: (-(exact[k] - out[k]), k))
    for k in rest[: n - sum(out.values())]:
        out[k] += 1
    return out


def pilot_subset(
    items: Sequence[DatasetItem],
    *,
    n_train: int = PILOT_TRAIN,
    n_val: int = PILOT_VAL,
    seed: int = 0,
) -> list[DatasetItem]:
    """`n_train` items of the train split and `n_val` of the val split (tags: source, split),
    proportional by source within each split, drawn with `random.Random(seed)`. Train and val
    come from disjoint duplicate groups because the split is by group."""
    rng = random.Random(seed)
    out: list[DatasetItem] = []
    for split, n in (("train", n_train), ("val", n_val)):
        pool = sorted((i for i in items if i.tags[1] == split), key=lambda i: i.id)
        if n > len(pool):
            raise ValueError(f"pilot {split}: {n} requested, {len(pool)} available")
        by_source: dict[str, list[DatasetItem]] = {}
        for item in pool:
            by_source.setdefault(item.tags[0], []).append(item)
        alloc = _allocate(n, {s: len(v) for s, v in sorted(by_source.items())})
        for source in sorted(by_source):
            out.extend(rng.sample(by_source[source], alloc[source]))
    return sorted(out, key=lambda i: i.id)


# ---------------------------------------------------------------- building and writing


def make_item(
    item_id: str, text: str, *, source: str, split: str, answer: str | None = None
) -> DatasetItem:
    return DatasetItem(
        id=item_id,
        lang="es",
        text=text,
        source=SOURCE_STRINGS[source],
        license=LICENSES[source],
        author=AUTHOR,
        chat=True,
        answer=answer,
        tags=(source, split),
    )


def _ordered(counter: Counter[str], order: Sequence[str]) -> dict[str, int]:
    return {r: counter[r] for r in order if counter[r]}


def build_prompts(
    es_rows: Sequence[Mapping[str, str]],
    en_rows: Sequence[Mapping[str, str]],
    bx_rows: Sequence[Mapping[str, Any]],
    *,
    banned: set[tuple[str, ...]],
    identifier: Identifier,
    n_general: int = N_GENERAL,
    val_frac: float = VAL_FRAC,
    seed: int = 0,
    max_math_chars: int = MAX_MATH_CHARS,
    max_ratio: float = MAX_RATIO,
    max_general_chars: int = MAX_GENERAL_CHARS,
) -> tuple[list[DatasetItem], dict[str, Any]]:
    """The full prompt set and its counts. Math: every aligned row that passes `screen_math`
    (id `gsm-<English index>`, answer = the English gold). General: Bactrian-X rows in the order
    of `random.Random(seed).shuffle`, screened until `n_general` pass (id `bx-<row index>`).
    Then the duplicate-group split over both sources together."""
    math_rows, align_drops = alignment(es_rows, en_rows)
    math_drops: Counter[str] = Counter(align_drops)
    prompts: list[tuple[str, str, str, str | None]] = []  # id, text, source, answer
    for row in math_rows:
        reason = screen_math(
            row, identifier=identifier, max_chars=max_math_chars, max_ratio=max_ratio
        )
        if reason:
            math_drops[reason] += 1
        else:
            prompts.append((f"gsm-{row.idx}", row.q_es.strip(), SOURCE_GSM, final_answer(row.a_en)))

    order = list(range(len(bx_rows)))
    random.Random(seed).shuffle(order)
    general_drops: Counter[str] = Counter()
    examined = kept = 0
    for i in order:
        if kept >= n_general:
            break
        examined += 1
        text = bactrian_prompt(bx_rows[i]["instruction"], bx_rows[i].get("input"))
        reason = screen_general(
            text, identifier=identifier, banned=banned, max_chars=max_general_chars
        )
        if reason:
            general_drops[reason] += 1
        else:
            kept += 1
            prompts.append((f"bx-{i}", text, SOURCE_BX, None))

    ids = [p[0] for p in prompts]
    groups = dedup_groups([p[1] for p in prompts])
    split = split_by_group(ids, groups, val_frac=val_frac, seed=seed)
    items = [
        make_item(pid, text, source=source, split=split[pid], answer=answer)
        for pid, text, source, answer in prompts
    ]
    items.sort(key=lambda i: i.id)

    per_split = {s: Counter(i.tags[0] for i in items if i.tags[1] == s) for s in ("train", "val")}
    group_sizes = Counter(groups)
    counts = {
        "sources": list(SOURCES),
        "by_source": {
            SOURCE_GSM: {
                "rows": len(es_rows),
                "en_rows": len(en_rows),
                "aligned": len(math_rows),
                "dropped": _ordered(math_drops, ALIGN_REASONS + MATH_REASONS),
                "kept": sum(1 for p in prompts if p[2] == SOURCE_GSM),
            },
            SOURCE_BX: {
                "rows": len(bx_rows),
                "requested": n_general,
                "examined": examined,
                "dropped": _ordered(general_drops, GENERAL_REASONS),
                "kept": kept,
            },
        },
        "n_items": len(items),
        "splits": {s: {src: per_split[s][src] for src in SOURCES} for s in per_split},
        "groups": {
            "n_groups": len(group_sizes),
            "items_in_shared_groups": sum(v for v in group_sizes.values() if v > 1),
        },
        "params": {
            "seed": seed,
            "n_general": n_general,
            "val_frac": val_frac,
            "max_math_chars": max_math_chars,
            "max_ratio": max_ratio,
            "max_general_chars": max_general_chars,
            "ngram_n": NGRAM_N,
            "lid_threshold": LID_THRESHOLD,
            "solution_re": SOLUTION_RE.pattern,
        },
    }
    return items, counts


def write_items(items: Sequence[DatasetItem], path: Path) -> None:
    """Canonical bytes, so the file's sha256 equals `dataset_sha256(items)`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(items))
