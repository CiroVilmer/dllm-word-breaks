"""`metrics/response_language.py`: the language an IFEval item asks the answer to be in, from
lm-eval's doc (a fake doc loader here: no lm-eval, no datasets cache)."""

import pytest

from dllm_planners.data.schema import DatasetItem
from dllm_planners.metrics import response_language as rl

REV = "966cd89545d6b6acfd7638bc708b98261ca58e84"
DOCS = [
    {
        "prompt": "Write a poem.",
        "instruction_id_list": ["punctuation:no_comma", "language:response_language"],
        "kwargs": [{}, {"language": "vi"}],
    },
    {
        "prompt": "Escribe un poema.",
        "instruction_id_list": ["es:language:response_language"],
        "kwargs": [{"language": "de"}],
    },
    {
        "prompt": "Write a list.",
        "instruction_id_list": ["detectable_format:number_bullet_lists"],
        "kwargs": [{"num_bullets": 3}],
    },
]


def item(item_id, lang, text, doc_id, task="ifeval", source=f"google/IFEval@{REV}:x.jsonl"):
    return DatasetItem(
        id=item_id,
        lang=lang,
        text=text,
        source=source,
        license="x",
        author="t",
        task=task,
        doc_id=doc_id,
    )


def test_requested_language_from_the_instruction_kwargs():
    assert rl.requested_language(DOCS[0]) == "vi"
    assert rl.requested_language(DOCS[1]) == "de"  # IFEval_es's language prefix
    assert rl.requested_language(DOCS[2]) is None


def test_requested_languages_per_item_with_the_item_revision():
    loads = []

    def loader(task, revision):
        loads.append((task, revision))
        return DOCS

    items = [
        item("ifeval-en-0000", "en", "Write a poem.", 0),
        item("ifeval-en-0002", "en", "Write a list.", 2),
        item("mgsm-en-0000", "en", "Question", None, task="mgsm_native_cot_en"),
    ]
    got = rl.requested_languages(items, doc_loader=loader)
    assert got == {"ifeval-en-0000": ("vi", "ifeval_doc"), "ifeval-en-0002": (None, "ifeval_doc")}
    assert loads == [("ifeval", REV)]  # loaded once per (task, revision)


def test_a_doc_with_another_prompt_is_an_error():
    with pytest.raises(ValueError, match="another text"):
        rl.requested_languages(
            [item("ifeval-en-0000", "en", "Other.", 0)], doc_loader=lambda t, r: DOCS
        )


def test_a_doc_load_failure_is_an_oserror():
    def broken(task, revision):
        raise RuntimeError("offline and not cached")

    with pytest.raises(OSError, match="offline and not cached"):
        rl.requested_languages(
            [item("ifeval-en-0000", "en", "Write a poem.", 0)], doc_loader=broken
        )
