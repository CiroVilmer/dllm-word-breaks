import codecs
import json
import re
from pathlib import Path

import pytest

from dllm_planners.data.io import read_dataset
from dllm_planners.data.schema import DatasetItem

REPO = Path(__file__).resolve().parents[2]
CLOSING = "Escribe un texto en prosa de unas doscientas palabras."
TOPICS = {"science", "health", "sport", "history", "technology", "law", "geography", "cooking"}


def row(id_: str, text: str = "Explica algo.") -> dict:
    return {
        "id": id_,
        "lang": "es",
        "text": text,
        "chat": True,
        "system": None,
        "reference": None,
        "answer": None,
        "tags": ["science"],
        "source": "hand-written",
        "license": "CC-BY-4.0",
        "author": "t",
    }


def write(path: Path, rows: list[dict], **dump_kwargs) -> Path:
    path.write_text("".join(json.dumps(r, **dump_kwargs) + "\n" for r in rows), encoding="utf-8")
    return path


def test_duplicate_id_rejected(tmp_path):
    p = write(tmp_path / "d.jsonl", [row("a"), row("a")])
    with pytest.raises(ValueError, match="duplicate"):
        read_dataset(p)


@pytest.mark.parametrize("bad", ["a.b", "", "x" * 65, "a/b", "ñ"])
def test_bad_id_rejected(tmp_path, bad):
    p = write(tmp_path / "d.jsonl", [row(bad)])
    with pytest.raises(ValueError):
        read_dataset(p)


def test_id_with_dot_rejected(tmp_path):
    with pytest.raises(ValueError):
        read_dataset(write(tmp_path / "d.jsonl", [row("es.001")]))


def test_empty_text_rejected(tmp_path):
    with pytest.raises(ValueError, match="empty text"):
        read_dataset(write(tmp_path / "d.jsonl", [row("a", "  ")]))


def test_sha_stable_under_resave(tmp_path):
    rows = [row("b", "Descripción única."), row("a")]
    _, sha1 = read_dataset(write(tmp_path / "1.jsonl", rows))
    resaved = write(tmp_path / "2.jsonl", list(reversed(rows)), ensure_ascii=True, indent=None)
    text = resaved.read_text(encoding="utf-8").replace("\n", "\r\n")
    resaved.write_bytes(("\r\n" + text).encode("utf-8"))
    items, sha2 = read_dataset(resaved)
    assert sha1 == sha2
    assert len(sha1) == 64
    assert {i.id: i.text for i in items}["b"] == "Descripción única."


def test_sha_stable_with_utf8_bom(tmp_path):
    rows = [row("b", "Descripción única."), row("a")]
    items1, sha1 = read_dataset(write(tmp_path / "1.jsonl", rows))
    plain = (tmp_path / "1.jsonl").read_bytes()
    bom = tmp_path / "bom.jsonl"
    bom.write_bytes(codecs.BOM_UTF8 + plain)
    items2, sha2 = read_dataset(bom)
    assert items1 == items2
    assert sha1 == sha2


def test_non_string_text_rejected_with_line(tmp_path):
    r = row("a")
    r["text"] = None
    with pytest.raises(ValueError, match=r"d\.jsonl:1"):
        read_dataset(write(tmp_path / "d.jsonl", [r]))


def test_string_tags_rejected(tmp_path):
    r = row("a")
    r["tags"] = "science"
    with pytest.raises(ValueError, match="tags"):
        read_dataset(write(tmp_path / "d.jsonl", [r]))


def test_positional_construction_rejected():
    with pytest.raises(TypeError):
        DatasetItem("a", "es", "x")  # type: ignore[misc]


def test_sha_changes_with_content(tmp_path):
    _, a = read_dataset(write(tmp_path / "1.jsonl", [row("a", "uno")]))
    _, b = read_dataset(write(tmp_path / "2.jsonl", [row("a", "dos")]))
    assert a != b


def test_item_defaults():
    item = DatasetItem(id="a", lang="es", text="x", source="s", license="l", author="a")
    assert item.chat is True and item.tags == ()


def test_shipped_spanish_draft_is_valid():
    items, sha = read_dataset(REPO / "datasets" / "es-handwritten-v1.jsonl")
    assert len(items) == 50 and len(sha) == 64
    assert [i.id for i in items] == [f"es-hw-{n:03d}" for n in range(1, 51)]
    counts: dict[str, int] = {}
    for it in items:
        assert it.lang == "es" and it.chat
        assert (it.source, it.license, it.author) == (
            "hand-written",
            "CC-BY-4.0",
            "claude-code-draft",
        )
        assert len(it.tags) == 1 and it.tags[0] in TOPICS
        assert not re.search(r"\d", it.text), it.id
        assert it.text.endswith(CLOSING), it.id
        assert len(it.text.split()) <= 40, it.id
        counts[it.tags[0]] = counts.get(it.tags[0], 0) + 1
    assert set(counts) == TOPICS and all(6 <= c <= 7 for c in counts.values())
