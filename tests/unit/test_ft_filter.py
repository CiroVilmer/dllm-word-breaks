"""The AR self-distillation filter (Task 4): `training.filter` over runs whose result.json files are
built by the harness's own serializer (`trace.sample.build_result` + `trace.io.write_sample`) from
hand-made `DecodeResult`s, so the format is the one the bench writes. A word-level fake tokenizer
and the word-vote fake language identifier stand in for NLD's tokenizer and fastText; no model."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from pathlib import Path

import pytest
import torch

from dllm_planners.decoding.records import DecodeResult, StepRecord
from dllm_planners.decoding.types import Counters
from dllm_planners.trace.io import write_manifest, write_sample
from dllm_planners.trace.sample import build_result
from dllm_planners.training.filter import (
    REASONS,
    TrainExample,
    export_audit,
    filter_run,
    read_train,
    write_train,
)
from dllm_planners.training.prompts import (
    SOURCE_BX,
    SOURCE_GSM,
    dataset_sha256,
    make_item,
    write_items,
)
from tests.support.fake_identifier import FakeIdentifier
from tests.support.word_traces import make_manifest

EOS = 11
MASK = 100
FILLER = 1  # prompt filler id
NEWLINE = 2
SPECIAL_TEXT = {EOS: "<|im_end|>", MASK: "<|mask|>", FILLER: "P", NEWLINE: "\n"}


class WordTokenizer:
    """One token per word (text " word"), plus the special ids above. Prefix-consistent decode."""

    def __init__(self) -> None:
        self.added_tokens_decoder = {EOS: None, MASK: None}
        self._ids: dict[str, int] = {}
        self._words: dict[int, str] = {}

    def word_id(self, word: str) -> int:
        if word not in self._ids:
            i = 200 + len(self._ids)
            self._ids[word], self._words[i] = i, word
        return self._ids[word]

    def encode(self, text: str) -> list[int]:
        return [NEWLINE if w == "\n" else self.word_id(w) for w in re.findall(r"\n|[^\s]+", text)]

    def _text(self, i: int) -> str:
        if i in SPECIAL_TEXT:
            return SPECIAL_TEXT[i]
        return " " + self._words.get(i, f"<{i}>")  # unnamed ids (prompt-only) print as <id>

    def convert_ids_to_tokens(self, ids):
        return [self._text(int(i)).replace(" ", "Ġ") for i in ids]

    def decode(self, ids, **kwargs) -> str:
        return "".join(self._text(int(i)) for i in ids)


TOK = WordTokenizer()

ES_MATH = "el perro tiene 3 huevos y luego 15 más\nla respuesta es 18"
EN_MATH = "the dog has 3 eggs and then 15 more\nthe answer is 18"
ES_WRONG = "el perro tiene 3 huevos y luego 14 más\nla respuesta es 17"
ES_GENERAL = "la casa de el perro es muy roja y el parque es muy grande hoy"
EN_GENERAL = "the house of the dog is very red and the park is very big today"


def decoded(prompt_ids: list[int], gen: list[int], stopped_by: str) -> DecodeResult:
    """An AR-like decode: one decode forward per generated token."""
    p = len(prompt_ids)
    steps = tuple(
        StepRecord(
            fwd=k,
            role="decode",
            block=None,
            win=None,
            n_masked_total=1,
            n_masked_win=1,
            cand=(p + k,),
            conf=(0.9,),
            entropy=(0.1,),
            top_ids=((t,),),
            top_p=((0.9,),),
            chosen=(p + k,),
            tok=(t,),
            why=("topk",),
            chosen_conf=(0.9,),
            chosen_rank=(0,),
            group=None,
            units=None,
            cost={},
        )
        for k, t in enumerate(gen)
    )
    return DecodeResult(
        tokens=torch.tensor(prompt_ids + gen),
        output_ids=tuple(prompt_ids + gen),
        prompt_len=p,
        steps=steps,
        counters=Counters({"decode": len(gen)}, len(gen), 0.0),
        wall_s=0.1,
        stopped_by=stopped_by,
    )


def sample(sid: str, text: str, *, eos: bool = True, prompt: list[int] | None = None, pad=0):
    """(sample id, prompt ids, generated ids, stopped_by). `pad` inserts that many "el" tokens
    after the first token, to reach a given length."""
    gen = TOK.encode(text)
    gen = gen[:1] + [TOK.word_id("el")] * pad + gen[1:]
    if eos:
        gen.append(EOS)
    prompt = prompt if prompt is not None else [FILLER] * 10
    return sid, prompt, gen, "stop_token" if eos else "length"


def write_run(tmp_path: Path, items, samples, *, name: str = "run") -> Path:
    run_dir = tmp_path / name
    manifest = make_manifest(
        name, model_key="nemotron-labs-diffusion-3b-ar", paradigm="autoregressive"
    )
    manifest["model"].update(mask_id=MASK, stop_ids=[EOS], vocab_size=1000)
    manifest["dataset"]["sha256"] = dataset_sha256(items)
    write_manifest(run_dir, manifest)
    for sid, prompt, gen, stopped_by in samples:
        result = decoded(prompt, gen, stopped_by)
        built = build_result(
            result, tokenizer=TOK, sample_id=sid, prompt_text="q", special_ids=frozenset({EOS})
        )
        write_sample(run_dir, sid, result.steps, built)
    return run_dir


def math(item_id: str, answer: str = "18", split: str = "train"):
    return make_item(item_id, "¿cuántos huevos?", source=SOURCE_GSM, split=split, answer=answer)


def general(item_id: str, split: str = "train"):
    return make_item(item_id, "describe la casa", source=SOURCE_BX, split=split)


def run_filter(tmp_path, items, samples):
    run_dir = write_run(tmp_path, items, samples)
    return filter_run(run_dir, items, identifier=FakeIdentifier.by_words())


def reasons(result) -> dict[str, str]:
    return {d.id: d.reason for d in result.rejected}


def test_filter_keeps_correct_math_ending_in_eos(tmp_path):
    items = [math("gsm-1")]
    sid, prompt, gen, stopped_by = sample("gsm-1", ES_MATH)
    res = run_filter(tmp_path, items, [(sid, prompt, gen, stopped_by)])
    assert res.rejected == []
    (kept,) = res.kept
    ex = kept.example
    assert ex == TrainExample("gsm-1", "train", SOURCE_GSM, prompt, gen)
    assert ex.target_ids[-1] == EOS and ex.target_ids.count(EOS) == 1
    assert kept.extracted == 18.0
    c = res.counts["by_source"][SOURCE_GSM]
    assert c["kept"] == 1 and c["rejected"] == {} and c["target_tokens"] == len(gen)


def test_filter_rejects_capped_math(tmp_path):
    # Review Focus 5: the number is right but the output hit the cap without an EOS
    items = [math("gsm-1")]
    s = sample("gsm-1", ES_MATH, eos=False, pad=512 - len(TOK.encode(ES_MATH)))
    assert len(s[2]) == 512 and EOS not in s[2]
    res = run_filter(tmp_path, items, [s])
    assert res.kept == [] and reasons(res) == {"gsm-1": "capped"}
    c = res.counts["by_source"][SOURCE_GSM]
    assert c["rejected"] == {"capped": 1} and c["no_eos"] == 1 and c["truncated"] == 0


def test_filter_accepts_genuine_eos_at_token_512(tmp_path):
    items = [math("gsm-1"), math("gsm-2")]
    n_text = len(TOK.encode(ES_MATH))
    with_eos = sample("gsm-1", ES_MATH, eos=True, pad=511 - n_text)
    without = sample("gsm-2", ES_MATH, eos=False, pad=512 - n_text)
    assert len(with_eos[2]) == 512 and with_eos[2][-1] == EOS
    assert len(without[2]) == 512 and EOS not in without[2]
    res = run_filter(tmp_path, items, [with_eos, without])
    assert [d.id for d in res.kept] == ["gsm-1"]
    assert res.kept[0].example.target_ids == with_eos[2]  # nothing appended, nothing cut
    assert reasons(res) == {"gsm-2": "capped"}


def test_filter_drops_too_long_before_eos_handling(tmp_path):
    # Review Focus 5: too long AND capped counts as too_long; never truncated
    items = [math("gsm-1"), math("gsm-2"), math("gsm-3")]
    n_text = len(TOK.encode(ES_MATH))
    long_prompt = [FILLER] * 600
    capped_long = sample("gsm-1", ES_MATH, eos=False, prompt=long_prompt, pad=430 - n_text)
    eos_long = sample("gsm-2", ES_MATH, eos=True, prompt=long_prompt, pad=425 - n_text)
    exact = sample("gsm-3", ES_MATH, eos=True, prompt=long_prompt, pad=423 - n_text)
    assert len(long_prompt) + len(eos_long[2]) == 1026
    assert len(long_prompt) + len(exact[2]) == 1024  # at the limit: allowed
    res = run_filter(tmp_path, items, [capped_long, eos_long, exact])
    assert reasons(res) == {"gsm-1": "too_long", "gsm-2": "too_long"}
    assert [d.id for d in res.kept] == ["gsm-3"]
    c = res.counts["by_source"][SOURCE_GSM]
    assert c["rejected"] == {"too_long": 2}
    assert c["no_eos"] == 1  # the capped one is still counted as having no EOS


def test_filter_requires_spanish_output_for_math_and_general(tmp_path):
    items = [
        math("gsm-1"),  # English, right number -> not_spanish (before the answer check)
        math("gsm-2"),  # Spanish, wrong number -> wrong_answer
        general("bx-1"),  # Spanish
        general("bx-2"),  # English
        general("bx-3"),  # only EOS -> empty
        general("bx-4"),  # too few words to identify -> not_spanish
    ]
    res = run_filter(
        tmp_path,
        items,
        [
            sample("gsm-1", EN_MATH),
            sample("gsm-2", ES_WRONG),
            sample("bx-1", ES_GENERAL),
            sample("bx-2", EN_GENERAL),
            ("bx-3", [FILLER] * 5, [EOS], "stop_token"),
            sample("bx-4", "sí claro"),
        ],
    )
    assert [d.id for d in res.kept] == ["bx-1"]
    assert reasons(res) == {
        "gsm-1": "not_spanish",
        "gsm-2": "wrong_answer",
        "bx-2": "not_spanish",
        "bx-3": "empty",
        "bx-4": "not_spanish",
    }
    by = res.counts["by_source"]
    assert by[SOURCE_GSM]["rejected"] == {"not_spanish": 1, "wrong_answer": 1}
    assert by[SOURCE_BX]["rejected"] == {"empty": 1, "not_spanish": 2}
    assert by[SOURCE_BX]["not_spanish_unidentified"] == 1
    assert set(by[SOURCE_BX]["rejected"]) <= set(REASONS)


def test_prompt_ids_copied_verbatim(tmp_path):
    # the prompt may hold id 11 itself (a chat template): only the output is cut at the EOS
    prompt = [5, EOS, 7, 3, 3, MASK, 42]
    items = [general("bx-1", split="train"), general("bx-2", split="val")]
    res = run_filter(
        tmp_path,
        items,
        [sample("bx-1", ES_GENERAL, prompt=prompt), sample("bx-2", ES_GENERAL, prompt=[9, 8])],
    )
    examples = [d.example for d in res.kept]
    assert examples[0].prompt_ids == prompt
    paths = write_train(examples, tmp_path / "out")
    assert [p.name for p in paths] == ["train-v1.jsonl", "val-v1.jsonl"]
    train, val = (read_train(p) for p in paths)
    assert train == [examples[0]] and val == [examples[1]]
    sidecar = paths[0].with_name("train-v1.jsonl.sha256")
    assert sidecar.read_text("utf-8").split()[1] == "train-v1.jsonl"
    with pytest.raises(FileExistsError):
        write_train(examples, tmp_path / "out")
    paths[0].write_bytes(paths[0].read_bytes() + b"\n")
    with pytest.raises(ValueError, match="sha256"):
        read_train(paths[0])


def test_filter_refuses_a_run_of_another_dataset(tmp_path):
    items = [general("bx-1")]
    run_dir = write_run(tmp_path, items, [sample("bx-1", ES_GENERAL)])
    other = [general("bx-1"), general("bx-2")]
    with pytest.raises(ValueError, match="dataset"):
        filter_run(run_dir, other, identifier=FakeIdentifier.by_words())


def test_audit_sheet_is_blinded(tmp_path):
    items = [math(f"gsm-{i}") for i in range(6)] + [general("bx-1")]
    samples = [sample(f"gsm-{i}", ES_MATH) for i in range(3)]
    samples += [sample(f"gsm-{i}", ES_WRONG) for i in range(3, 6)]
    samples.append(sample("bx-1", ES_GENERAL))
    res = run_filter(tmp_path, items, samples)
    out_dir, key_dir = tmp_path / "audit", tmp_path / "audit-key"
    sheet_path, key_path = export_audit(
        res.kept, res.rejected, n=2, seed=0, out_dir=out_dir, key_dir=key_dir
    )
    assert sheet_path.parent == out_dir and key_path.parent == key_dir
    assert not (out_dir / "key.csv").exists()
    with sheet_path.open(encoding="utf-8", newline="") as fh:
        sheet = list(csv.DictReader(fh))
    with key_path.open(encoding="utf-8", newline="") as fh:
        key = list(csv.DictReader(fh))
    assert list(sheet[0]) == ["row_id", "question", "output_text", "human_answer"]
    assert len(sheet) == len(key) == 4  # 2 kept + 2 rejected, math only
    assert all(r["human_answer"] == "" for r in sheet)
    # nothing in the sheet tells kept from rejected: same question, no ids, status or answers
    assert {r["question"] for r in sheet} == {"¿cuántos huevos?"}
    assert {k["status"] for k in key} == {"kept", "wrong_answer"}
    assert {k["source"] for k in key} == {SOURCE_GSM}
    assert [k["row_id"] for k in key] == [r["row_id"] for r in sheet]
    for s, k in zip(sheet, key, strict=True):
        assert (k["status"] == "kept") == ("18" in s["output_text"].split()[-1])
        assert k["item_id"] not in json.dumps(s)
    again = export_audit(
        res.kept, res.rejected, n=2, seed=0, out_dir=tmp_path / "b", key_dir=tmp_path / "bk"
    )
    assert again[0].read_bytes() == sheet_path.read_bytes()
    assert again[1].read_bytes() == key_path.read_bytes()


def load_cli():
    spec = importlib.util.spec_from_file_location(
        "ft_data_cli", Path(__file__).resolve().parents[2] / "scripts" / "ft_data.py"
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_cli_filter_and_audit_write_manifests(tmp_path, monkeypatch):
    import dllm_planners.metrics.lid as lid

    monkeypatch.setattr(lid, "get_identifier", FakeIdentifier.by_words)
    items = [math("gsm-1"), math("gsm-2"), general("bx-1", split="val"), general("bx-2")]
    run_dir = write_run(
        tmp_path,
        items,
        [sample("gsm-1", ES_MATH), sample("gsm-2", ES_WRONG), sample("bx-1", ES_GENERAL)],
    )
    dataset = tmp_path / "prompts.jsonl"
    write_items(items, dataset)
    cli = load_cli()
    out = tmp_path / "ft"
    args = ["filter", "--run", str(run_dir), "--dataset", str(dataset), "--out-dir", str(out)]
    assert cli.main(args) == 1  # bx-2 has no sample: a partial run is refused
    assert not out.exists()
    assert cli.main([*args, "--allow-partial"]) == 0
    record = json.loads((out / "filter-v1.manifest.json").read_text("utf-8"))
    assert record["inputs"]["run_id"] == "run"
    assert record["inputs"]["model"]["key"] == "nemotron-labs-diffusion-3b-ar"
    assert record["inputs"]["dataset"]["items_sha256"] == dataset_sha256(items)
    assert record["counts"]["n_missing"] == 1 and record["counts"]["n_kept"] == 2
    assert {"sha", "dirty"} <= set(record["git"])
    assert record["files"]["train-v1.jsonl"]["n_examples"] == 1
    assert [e.id for e in read_train(out / "val-v1.jsonl")] == ["bx-1"]
    assert cli.main([*args, "--allow-partial"]) == 1  # frozen: never overwritten

    audit = ["audit", "--run", str(run_dir), "--dataset", str(dataset), "--n", "5"]
    audit += ["--out-dir", str(tmp_path / "audit"), "--key-dir", str(tmp_path / "audit-key")]
    assert cli.main(audit) == 1  # tmp_path is not gitignored: the key would leak
    assert not (tmp_path / "audit-key").exists()
    monkeypatch.setattr(cli, "_is_gitignored", lambda folder: True)
    assert cli.main(audit) == 0
    record = json.loads((tmp_path / "audit" / "audit.manifest.json").read_text("utf-8"))
    assert record["pools"] == {"kept": 1, "wrong_answer": 1} and record["seed"] == 0
    assert record["inclusion_probability"] == {"kept": 1.0, "wrong_answer": 1.0}
    assert (tmp_path / "audit-key" / "key.csv").is_file()


# ---------------------------------------------------------------- audit scoring

KEY_ROWS = [
    # row_id, status, gold, extracted
    ("r000", "kept", "18", "18"),
    ("r001", "wrong_answer", "18", "17"),
    ("r002", "kept", "5", "5"),
    ("r003", "wrong_answer", "3.5", ""),
    ("r004", "kept", "1600", "1600"),
    ("r005", "wrong_answer", "7", "8"),
]


def question_of(i: int) -> str:
    return f"¿pregunta número {i}?\nCon dos líneas."


def write_labelled(tmp_path, human: dict[str, str], *, item_of=lambda i: f"gsm-{i}", name="key"):
    """A labelled sheet and its key, in the export's formats (filter.SHEET_FIELDS, KEY_FIELDS):
    row i holds the question of item gsm-i; `item_of` maps row i to the item the key names."""
    from dllm_planners.training.filter import KEY_FIELDS, SHEET_FIELDS

    sheet, key = tmp_path / "sheet.csv", tmp_path / f"{name}.csv"
    with sheet.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_FIELDS, lineterminator="\n")
        w.writeheader()
        for i, (row_id, *_) in enumerate(KEY_ROWS):
            w.writerow(
                {
                    "row_id": row_id,
                    "question": question_of(i),
                    "output_text": f"salida {i}\nla respuesta es {i}",
                    "human_answer": human[row_id],
                }
            )
    with key.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=KEY_FIELDS, lineterminator="\n")
        w.writeheader()
        for i, (row_id, status, gold, extracted) in enumerate(KEY_ROWS):
            w.writerow(
                {
                    "row_id": row_id,
                    "item_id": item_of(i),
                    "split": "train",
                    "source": SOURCE_GSM,
                    "status": status,
                    "gold_answer": gold,
                    "extracted_answer": extracted,
                }
            )
    return sheet, key


def export_record(key, items_sha: str = "items") -> dict:
    """The parts of audit.manifest.json that score_audit and the CLI read."""
    from dllm_planners.training.filter import sha256_file

    return {
        "inputs": {"dataset": {"items_sha256": items_sha}},
        "drawn": {"kept": 3, "wrong_answer": 3},
        "files": {"key.csv": sha256_file(key)},
    }


QUESTIONS = {f"gsm-{i}": question_of(i) for i in range(len(KEY_ROWS))}


ALL_LABELLED = {
    "r000": "18",  # kept, right: true accept
    "r001": "18",  # rejected, but the output does give the gold: false reject
    "r002": "4",  # kept, but the output commits to 4: false accept
    "r003": "none",  # rejected, no final answer: true reject, extractor agrees (nothing)
    "r004": "1600.0",  # kept, right (same number)
    "r005": "8",  # rejected, right: true reject
}


def test_score_audit_counts_false_accepts_and_rejects(tmp_path):
    from dllm_planners.training.filter import score_audit

    sheet, key = write_labelled(tmp_path, ALL_LABELLED)
    s = score_audit(sheet, key, max_false_accept_rate=0.5)
    kept, rej = s["strata"]["kept"], s["strata"]["wrong_answer"]
    assert (kept["n_rows"], kept["n_labelled"], kept["n_unlabelled"]) == (3, 3, 0)
    assert kept["n_false"] == 1 and kept["false_rows"] == ["r002"]
    assert kept["rate"] == pytest.approx(1 / 3)
    lo, hi = kept["wilson_95"]
    assert 0 < lo < 1 / 3 < hi < 1
    assert rej["n_false"] == 1 and rej["false_rows"] == ["r001"]
    assert rej["n_no_answer"] == 1
    # extraction disagreements: human vs extractor, apart from correctness
    assert kept["n_extraction_disagree"] == 1  # r002 (4 vs 5)
    assert rej["n_extraction_disagree"] == 1  # r001 (18 vs 17); r003 none vs nothing agrees
    assert s["verdict"] == "pass"  # 1/3 <= 0.5
    assert score_audit(sheet, key, max_false_accept_rate=0.10)["verdict"] == "block"


def test_score_audit_incomplete_sheet_scores_the_labelled_rows(tmp_path):
    from dllm_planners.training.filter import score_audit

    sheet, key = write_labelled(tmp_path, {**ALL_LABELLED, "r002": "", "r005": " "})
    s = score_audit(sheet, key, max_false_accept_rate=0.10)
    assert s["verdict"] == "incomplete"
    assert s["strata"]["kept"]["n_labelled"] == 2 and s["strata"]["kept"]["n_unlabelled"] == 1
    assert s["strata"]["kept"]["n_false"] == 0
    assert s["strata"]["wrong_answer"]["n_unlabelled"] == 1


@pytest.mark.parametrize("bad", ["1,600", "1.600.000", "dieciocho", "$18"])
def test_score_audit_refuses_ambiguous_answers(tmp_path, bad):
    from dllm_planners.training.filter import score_audit

    sheet, key = write_labelled(tmp_path, {**ALL_LABELLED, "r000": bad})
    with pytest.raises(ValueError, match="r000"):
        score_audit(sheet, key)


def test_score_audit_refuses_a_sheet_from_another_export(tmp_path):
    from dllm_planners.training.filter import score_audit

    sheet, key = write_labelled(tmp_path, ALL_LABELLED)
    with sheet.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    with sheet.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(rows[:-1])  # drop r005
    with pytest.raises(ValueError, match="rows"):
        score_audit(sheet, key)


def test_cli_audit_score_writes_the_report(tmp_path, capsys):
    from dllm_planners.training import filter as F

    (tmp_path / "orig").mkdir()
    sheet, key = write_labelled(tmp_path, ALL_LABELLED)
    items = [
        make_item(i, q, source=SOURCE_GSM, split="train", answer="1") for i, q in QUESTIONS.items()
    ]
    dataset = tmp_path / "prompts.jsonl"
    write_items(items, dataset)
    blank, _ = write_labelled(tmp_path / "orig", {r: "" for r in ALL_LABELLED}, name="k")
    record = export_record(key, dataset_sha256(items))
    record["files"]["sheet.csv"] = F.sha256_file(blank)
    manifest = tmp_path / "audit.manifest.json"
    manifest.write_text(json.dumps(record), encoding="utf-8")
    cli = load_cli()
    out = tmp_path / "score.json"
    base = ["audit-score", "--sheet", str(sheet), "--key", str(key)]
    base += ["--manifest", str(manifest), "--original-sheet", str(blank), "--dataset", str(dataset)]
    assert cli.main([*base, "--out", str(out)]) == 0
    report = json.loads(out.read_text("utf-8"))
    assert report["verdict"] == "block"  # default threshold 0.10: 1/3 false accepts
    assert report["max_false_accept_rate"] == 0.10
    assert report["bound"] == {"manifest": True, "questions": True, "original": True}
    assert report["inputs"]["sheet"]["sha256"] and report["inputs"]["key"]["sha256"]
    assert cli.main([*base[:8], str(sheet), *base[9:]]) == 1  # not the export's unlabelled sheet
    assert report["inputs"]["dataset"]["items_sha256"] == dataset_sha256(items)
    assert "block" in capsys.readouterr().out
    assert cli.main([*base, "--out", str(out)]) == 1  # never overwritten
    assert cli.main([*base, "--max-false-accept-rate", "nan"]) == 1
    other = tmp_path / "other.jsonl"
    write_items(items[:-1], other)
    assert cli.main([*base[:-1], str(other)]) == 1  # not the dataset the export read
    bad = tmp_path / "bad.csv"
    bad.write_text("row_id,question,output_text,human_answer\nr999,q,o,1\n", encoding="utf-8")
    assert cli.main(["audit-score", "--sheet", str(bad), *base[3:]]) == 1


def test_score_audit_binds_the_key_to_its_export_and_items(tmp_path):
    from dllm_planners.training.filter import score_audit

    sheet, key = write_labelled(tmp_path, ALL_LABELLED)
    record = export_record(key)
    s = score_audit(sheet, key, max_false_accept_rate=0.5, manifest=record, questions=QUESTIONS)
    assert s["verdict"] == "pass" and s["bound"]["manifest"] and s["bound"]["questions"]
    # another export of the same size: the same row ids, other items behind them
    _, pilot = write_labelled(tmp_path, ALL_LABELLED, item_of=lambda i: f"gsm-{5 - i}", name="p")
    with pytest.raises(ValueError, match="question"):
        score_audit(sheet, pilot, questions=QUESTIONS)
    with pytest.raises(ValueError, match="not the key"):
        score_audit(sheet, pilot, manifest=record)
    with pytest.raises(ValueError, match="per stratum"):
        score_audit(sheet, key, manifest={**record, "drawn": {"kept": 50, "wrong_answer": 50}})
    # a spreadsheet's line endings and trimmed blanks do not break the binding
    text = sheet.read_text("utf-8").replace("\nCon dos", "\r\n  Con dos")
    sheet.write_text(text, encoding="utf-8")
    assert score_audit(sheet, key, questions=QUESTIONS, max_false_accept_rate=0.5)["verdict"] == (
        "pass"
    )


@pytest.mark.parametrize("rate", [float("nan"), -0.1, 1.5])
def test_score_audit_refuses_a_threshold_outside_0_1(tmp_path, rate):
    from dllm_planners.training.filter import score_audit

    sheet, key = write_labelled(tmp_path, ALL_LABELLED)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        score_audit(sheet, key, max_false_accept_rate=rate)


def test_score_audit_refuses_a_key_without_kept_rows(tmp_path):
    from dllm_planners.training.filter import score_audit

    sheet, key = write_labelled(tmp_path, ALL_LABELLED)
    key.write_text(key.read_text("utf-8").replace(",kept,", ",wrong_answer,"), encoding="utf-8")
    with pytest.raises(ValueError, match="no kept row"):
        score_audit(sheet, key)
    header_only = tmp_path / "empty.csv"
    header_only.write_text("row_id,question,output_text,human_answer\n", encoding="utf-8")
    empty_key = tmp_path / "empty-key.csv"
    empty_key.write_text(key.read_text("utf-8").splitlines()[0] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no kept row"):
        score_audit(header_only, empty_key)


def test_score_audit_reads_a_sheet_saved_by_a_spanish_spreadsheet(tmp_path):
    """Excel in a Spanish locale saves CSV with a UTF-8 BOM and `;` as the delimiter."""
    from dllm_planners.training.filter import score_audit

    sheet, key = write_labelled(tmp_path, ALL_LABELLED)
    with sheet.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    rows[1][1] = "¿Cuántos huevos, en total?"  # a comma inside a quoted field
    excel = tmp_path / "sheet-excel.csv"
    with excel.open("w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh, delimiter=";", lineterminator="\r\n").writerows(rows)
    assert excel.read_bytes().startswith(b"\xef\xbb\xbf")
    assert score_audit(excel, key, max_false_accept_rate=0.5) == score_audit(
        sheet, key, max_false_accept_rate=0.5
    )


def test_score_audit_refuses_labels_moved_to_other_outputs(tmp_path):
    """Sorting the output and label columns in a spreadsheet keeps ids and questions in place."""
    from dllm_planners.training.filter import score_audit, sha256_file

    (tmp_path / "orig").mkdir()
    blank, _ = write_labelled(tmp_path / "orig", {r: "" for r in ALL_LABELLED})
    sheet, key = write_labelled(tmp_path, ALL_LABELLED)
    record = {**export_record(key), "files": {"key.csv": sha256_file(key)}}
    record["files"]["sheet.csv"] = sha256_file(blank)
    ok = score_audit(sheet, key, manifest=record, original=blank, max_false_accept_rate=0.5)
    assert ok["bound"]["original"] and ok["verdict"] == "pass"
    with sheet.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    rows[1][2:], rows[2][2:] = rows[2][2:], rows[1][2:]  # r000 and r001 swap output and label
    with sheet.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(rows)
    with pytest.raises(ValueError, match="r000: its output_text"):
        score_audit(sheet, key, manifest=record, original=blank)
    with pytest.raises(ValueError, match="not the sheet this export wrote"):
        score_audit(blank, key, manifest=record, original=sheet)
