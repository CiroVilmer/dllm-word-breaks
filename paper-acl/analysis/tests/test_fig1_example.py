"""Tests of the Figure 1 extractor: synthetic runs in tmp_path, plus one check of the written
JSON when the real runs exist."""

import json
from pathlib import Path

import fig1_example as F
import pytest

CONF = "run-k4"
FRONT = "run-l2r"
ITEM = "flores-es-0001"


def _tokens(pieces, fwds, start_pos=10):
    toks, cut = [], 0
    for k, (piece, fwd) in enumerate(zip(pieces, fwds, strict=True)):
        toks.append(
            {
                "pos": start_pos + k,
                "id": 1000 + k,
                "piece": piece,
                "reveal_fwd": fwd,
                "conf": 0.5 + 0.01 * k,
                "char_span": [cut, cut + len(piece)],
            }
        )
        cut += len(piece)
    return toks


def _write_run(root, run_id, item, pieces, fwds, planner):
    d = root / run_id / "samples" / item
    d.mkdir(parents=True)
    result = {"output_text": "".join(pieces), "tokens": _tokens(pieces, fwds)}
    (d / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    manifest = {"model": {"hf_id": "org/m", "key": "m", "revision": "abc"}, "planner": planner}
    (root / run_id / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def runs(tmp_path):
    # Confidence run: "sancada" = " sanc" + "ada", both committed in pass 7 (same pass).
    _write_run(
        tmp_path,
        CONF,
        ITEM,
        ["La", " venta", " sea", " sanc", "ada", " con", " una", " multa", "."],
        [3, 2, 5, 7, 7, 4, 1, 6, 8],
        {"name": "top-k", "count": {"rule": "top-k", "params": {"k": 4}}},
    )
    # Frontier run: "sancionada" = " sanc" + "ion" + "ada" in consecutive passes.
    _write_run(
        tmp_path,
        FRONT,
        ITEM,
        ["La", " venta", " sea", " sanc", "ion", "ada", " con", " una", " multa", "."],
        list(range(1, 11)),
        {"name": "l2r", "count": {"rule": "threshold-prefix", "params": {"tau": 1.0}}},
    )
    return tmp_path


def test_words_and_token_mapping(runs):
    res = F.load_result(runs, CONF, ITEM)
    words = F.words_of(res["output_text"])
    assert [w for _, _, w in words] == ["La", "venta", "sea", "sancada", "con", "una", "multa"]
    ws, we, _ = words[3]
    assert F.tokens_in_span(res["tokens"], ws, we) == [3, 4]
    pieces = F.word_pieces(res, ws, we)
    assert [p["text"] for p in pieces] == [" sanc", "ada"]
    assert [p["letters"] for p in pieces] == ["sanc", "ada"]
    assert F.words_of("¿Qué?  año2") == [(1, 4, "Qué"), (7, 10, "año")]


def test_empty_span_inside_word_counts():
    toks = [{"pos": 0, "char_span": [0, 2]}, {"pos": 1, "char_span": [3, 3]}]
    assert F.tokens_in_span(toks, 2, 5) == [1]
    assert F.tokens_in_span(toks, 0, 3) == [0]


def test_same_pass_and_out_of_order():
    def mk(fwds):
        return [{"reveal_fwd": f} for f in fwds]

    assert F.order_defects(mk([7, 7])) == {"same_pass": True, "out_of_order": False}
    assert F.order_defects(mk([4, 5, 1])) == {"same_pass": False, "out_of_order": True}
    assert F.order_defects(mk([4, 5, 6])) == {"same_pass": False, "out_of_order": False}
    assert F.consecutive_passes(mk([4, 5, 6])) and not F.consecutive_passes(mk([4, 6]))


def test_relation_kinds():
    assert F.relation("botonesones", "botones", ["bot", "ones"], []) == "doubled_piece"
    assert F.relation("sancada", "sancionada", ["sanc", "ion", "ada"], []) == "dropped_piece"
    assert F.relation("xaria", "secretaria", ["secret", "aria"], ["x", "aria"]) is None
    assert F.relation("secrexx", "secretaria", ["secret", "aria"], []) == "shared_prefix"
    assert F.relation("botones", "botones", ["bot", "ones"], []) is None


def test_find_candidates(runs):
    cands = F.find_candidates(runs, CONF, FRONT)
    assert len(cands) == 1
    c = cands[0]
    assert (c["w_conf"], c["w_frontier"]) == ("sancada", "sancionada")
    assert c["relation"] == "dropped_piece"
    assert c["same_pass"] and not c["out_of_order"]
    assert (c["word_index_conf"], c["word_index_frontier"]) == (3, 3)
    assert [p["reveal_fwd"] for p in c["pieces_frontier"]] == [4, 5, 6]


def test_extract_window(runs):
    out = F.extract(runs, CONF, FRONT, ITEM, 3, 3, context_tokens=2)
    conf, front = out["confidence"], out["frontier"]
    assert [t["text"] for t in conf["tokens"]] == [" venta", " sea", " sanc", "ada", " con", " una"]
    assert [t["in_word"] for t in conf["tokens"]] == [False, False, True, True, False, False]
    assert conf["min_reveal_fwd"] == 1
    assert conf["model_id"] == "org/m" and conf["planner"]["count"]["params"]["k"] == 4
    assert [t["text"] for t in front["tokens"] if t["in_word"]] == [" sanc", "ion", "ada"]
    assert front["tokens"][0]["pos"] == 11 and "conf" in front["tokens"][0]
    assert front["min_reveal_fwd"] == 2


def test_write_json_has_source(runs, tmp_path):
    payload = F.extract(runs, CONF, FRONT, ITEM, 3, 3)
    out = tmp_path / "out" / "fig1.json"
    F.write_json(runs.parent, runs, payload, out)
    doc = json.loads(out.read_text(encoding="utf-8"))
    path = doc["source"]["confidence"]["path"]
    assert path.endswith(f"{CONF}/samples/{ITEM}/result.json")
    assert len(doc["source"]["frontier"]["sha256"]) == 64


GENERATED = Path(F.OUT_FILE)


@pytest.mark.skipif(not GENERATED.exists(), reason="generated/fig1_example.json not written")
def test_written_json_tokens_spell_the_word():
    doc = json.loads(GENERATED.read_text(encoding="utf-8"))
    try:
        root = F.default_data_root()
    except Exception:
        pytest.skip("no git data root")
    for side in ("confidence", "frontier"):
        src = root / doc["source"][side]["path"]
        if not src.exists():
            pytest.skip("real runs absent")
        assert F.sha256_file(src) == doc["source"][side]["sha256"]
        blk = doc[side]
        joined = "".join(t["text"] for t in blk["tokens"] if t["in_word"])
        assert [w for _, _, w in F.words_of(joined)] == [blk["word"]]
        assert blk["min_reveal_fwd"] == min(t["reveal_fwd"] for t in blk["tokens"])
