"""R3 word-rule agreement under prediction noise (Task 9) on hand-built traces and a fake tokenizer.

Steps are written with `trace.io.write_sample` from `StepRecord`s and the result dict is validated
against the trace schema, so the fixture cannot drift from what the writer emits."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest

from dllm_planners.analysis.word_rule_agreement import word_rule_agreement
from dllm_planners.decoding.records import StepRecord
from dllm_planners.tokenization.piece_table import PieceTable
from dllm_planners.trace.io import write_manifest, write_sample
from dllm_planners.trace.schema import SampleResult
from tests.support.fake_bpe import FakeBPETokenizer, decode_piece
from tests.support.word_traces import make_manifest

VOCAB = [
    "P",  # prompt filler
    "Ġcasa",
    "Ġroja",
    "roja",
    "Ġde",
    "Ġmi",
    "Ġab",
    "uela",
    "Ġvaca",
    ".",
    "<M>",  # mask (added)
    "<|im_end|>",  # stop (added)
]
MASK = VOCAB.index("<M>")
STOP = VOCAB.index("<|im_end|>")
TOK = FakeBPETokenizer(VOCAB, added_ids=[MASK, STOP])
TABLE = PieceTable.from_tokenizer(TOK)
PROMPT = [0, 0, 0]
P = len(PROMPT)


def ids(*pieces: str) -> list[int]:
    return [VOCAB.index(p) for p in pieces]


def decode_step(fwd, cand, top1, chosen, *, top_extra=None):
    """A decode row: candidates `cand` with top-1 predictions `top1`; `chosen` reveals (their tok
    is their top-1)."""
    top = {p: t for p, t in zip(cand, top1, strict=True)}
    return StepRecord(
        fwd=fwd,
        role="decode",
        block=P,
        win=(P, P + 32),
        n_masked_total=len(cand),
        n_masked_win=len(cand),
        cand=tuple(cand),
        conf=tuple(0.5 for _ in cand),
        entropy=tuple(1.0 for _ in cand),
        top_ids=tuple((top[p], top_extra if top_extra is not None else top[p]) for p in cand),
        top_p=tuple((0.5, 0.1) for _ in cand),
        chosen=tuple(chosen),
        tok=tuple(top[p] for p in chosen),
        why=tuple("topk" for _ in chosen),
        chosen_conf=tuple(0.5 for _ in chosen),
        chosen_rank=tuple(0 for _ in chosen),
        group=None,
        units=tuple((p,) for p in chosen),
        cost={},
    )


def result_dict(sample_id: str, output: list[int]) -> dict:
    text = "".join(decode_piece(VOCAB[i]) if i not in (MASK, STOP) else VOCAB[i] for i in output)
    tokens = [
        {
            "pos": P + k,
            "id": tid,
            "piece": VOCAB[tid],
            "reveal_fwd": 0,
            "reveal_group": None,
            "reveal_unit": 0,
            "conf": 0.5,
            "rank": 0,
            "forced": False,
            "word_id_true": None,
            "is_word_start_true": False,
        }
        for k, tid in enumerate(output)
    ]
    result = {
        "schema_version": "trace/0",
        "sample_id": sample_id,
        "prompt_ids": PROMPT,
        "prompt_text": "PPP",
        "output_ids": output,
        "output_text": text,
        "stopped_by": "stop_token",
        "tokens": tokens,
        "totals": {
            "n_generated": len(output),
            "nfe_decode": 1,
            "nfe_total": 1,
            "nfe_by_role": {"decode": 1},
            "nfe_per_token": 1.0,
            "tokens_processed_per_token": 1.0,
            "t_forward_s": 0.1,
            "wall_s": 0.1,
        },
    }
    SampleResult.model_validate(result)
    return result


def write_run(run_dir: Path, samples, *, dataset: str = "test") -> Path:
    manifest = make_manifest(run_dir.name)
    manifest["model"].update(mask_id=MASK, stop_ids=[STOP], vocab_size=len(VOCAB))
    manifest["dataset"]["name"] = dataset
    write_manifest(run_dir, manifest)
    for sample_id, output, steps in samples:
        sample_dir = write_sample(run_dir, sample_id, steps, result_dict(sample_id, output))
        assert (sample_dir / "steps.jsonl").exists()
    return run_dir


def run(tmp_path, samples, **kwargs):
    run_dir = write_run(tmp_path / "r1", samples, dataset=kwargs.pop("dataset", "test"))
    return word_rule_agreement([run_dir], TABLE, TOK, **kwargs)


def test_agreement_one_when_predictions_equal_final(tmp_path):
    # final: " casa roja de mi ab uela <stop>"; one step predicts all, then reveals in two steps
    out = ids("Ġcasa", "Ġroja", "Ġde", "Ġmi", "Ġab", "uela", "<|im_end|>")
    pos = [P + k for k in range(len(out))]
    steps = [
        decode_step(0, pos, out, pos[:3]),
        decode_step(1, pos[3:], out[3:], pos[3:]),
    ]
    report = run(tmp_path, [("mgsm-es-0001", out, steps)])
    es = report["by_language"]["es"]
    assert es["pairs"] == 21 + 6
    assert es["pair_agreement"] == 1.0
    assert es["wrong_join"] == 0 and es["wrong_split"] == 0
    assert es["token_agreement"] == 1.0
    assert es["steps_conflict_changed"] == 0
    assert es["steps_multi"] == 2


def test_detects_wrong_join_from_bad_prediction(tmp_path):
    # final " casa roja"; the step predicts "roja" (no space) for position 1: R3 joins it to
    # " casa", the truth has two words
    out = ids("Ġcasa", "Ġroja", "<|im_end|>")
    pos = [P, P + 1]
    steps = [
        decode_step(0, pos, ids("Ġcasa", "roja"), pos),
        decode_step(1, [P + 2], [STOP], [P + 2]),
    ]
    report = run(tmp_path, [("mgsm-es-0001", out, steps)])
    es = report["by_language"]["es"]
    assert es["pairs"] == 1
    assert es["wrong_join"] == 1 and es["wrong_split"] == 0
    assert es["pair_agreement"] == 0.0
    assert es["steps_conflict_changed"] == 1 and es["steps_multi"] == 1
    assert es["share_steps_conflict_changed"] == 1.0
    # position P + 1: R3 says word start P, truth P + 1; the stop step agrees
    assert es["token_agreement"] == 2 / 3


def test_detects_wrong_split_from_bad_prediction(tmp_path):
    # final " ab uela" (one word); predicted " ab" + " vaca": R3 splits
    out = ids("Ġab", "uela", "<|im_end|>")
    pos = [P, P + 1]
    steps = [
        decode_step(0, pos, ids("Ġab", "Ġvaca"), [P]),
        decode_step(1, [P + 1, P + 2], [VOCAB.index("uela"), STOP], [P + 1, P + 2]),
    ]
    report = run(tmp_path, [("x1", out, steps)])
    un = report["by_language"]["unknown"]
    assert un["wrong_split"] == 1 and un["wrong_join"] == 0
    assert un["steps_conflict_changed"] == 1


def test_reads_top1_not_the_final_token(tmp_path):
    # the top-1 differs from the final token (" vaca" vs " roja") but the relation is the same
    out = ids("Ġcasa", "Ġroja", "<|im_end|>")
    pos = [P, P + 1, P + 2]
    steps = [decode_step(0, pos, ids("Ġcasa", "Ġvaca", "<|im_end|>"), pos)]
    report = run(tmp_path, [("mgsm-es-0001", out, steps)])
    es = report["by_language"]["es"]
    assert es["pair_agreement"] == 1.0
    assert es["predicted_differs_from_final"] == 1


def test_unchosen_tie_takes_the_smallest_tied_id(tmp_path):
    # P + 1 is unchosen. VOCAB: "Ġroja" = 2, "roja" = 3; topk lists 3 first, tied with 2. The
    # builder's argmax takes the smaller id 2 (" roja", a new word); reading top_ids[0] would
    # predict "roja" (a continuation) and report a wrong join.
    out = ids("Ġcasa", "Ġroja", "<|im_end|>")
    step = decode_step(0, [P, P + 1], ids("Ġcasa", "roja"), [P])
    step = dataclasses.replace(
        step,
        top_ids=((1, 4, 5), (3, 2, 9)),
        top_p=((0.5, 0.1, 0.05), (0.25, 0.25, 0.1)),
    )
    es = run(tmp_path, [("mgsm-es-0001", out, [step])])["by_language"]["es"]
    assert es["wrong_join"] == 0 and es["pair_agreement"] == 1.0
    assert es["predicted_differs_from_final"] == 0


def test_all_k_tied_is_ambiguous_and_excluded(tmp_path):
    out = ids("Ġcasa", "Ġroja", "<|im_end|>")
    step = decode_step(0, [P, P + 1], ids("Ġcasa", "roja"), [P])
    step = dataclasses.replace(step, top_ids=((1, 4), (3, 2)), top_p=((0.5, 0.1), (0.25, 0.25)))
    es = run(tmp_path, [("mgsm-es-0001", out, [step])])["by_language"]["es"]
    assert es["candidates_ambiguous"] == 1
    assert es["candidates"] == 1 and es["pairs"] == 0


def test_chosen_uses_recorded_tok(tmp_path):
    # chosen P + 1 records tok " roja" although top_ids[0] is "roja": tok wins, and the
    # mismatch is counted
    out = ids("Ġcasa", "Ġroja", "<|im_end|>")
    step = decode_step(0, [P, P + 1], ids("Ġcasa", "roja"), [P, P + 1])
    step = dataclasses.replace(step, tok=tuple(ids("Ġcasa", "Ġroja")))
    es = run(tmp_path, [("mgsm-es-0001", out, [step])])["by_language"]["es"]
    assert es["chosen_tok_differs_from_top1"] == 1
    assert es["wrong_join"] == 0 and es["pair_agreement"] == 1.0


def test_forced_prefill_reveal_gives_left_context(tmp_path):
    # a prefill row force-reveals " ab" at P; the later decode row predicts "uela" at P + 1,
    # which R3 joins to it (without the prefill reveal its walk would stop at a mask)
    out = ids("Ġab", "uela", "<|im_end|>")
    prefill = dataclasses.replace(
        decode_step(0, [P], ids("Ġab"), [P]),
        role="prefill",
        cand=(),
        conf=(),
        entropy=(),
        top_ids=(),
        top_p=(),
        why=("forced:prefill_argmax",),
        units=None,
    )
    step = decode_step(1, [P + 1, P + 2], ids("uela", "<|im_end|>"), [P + 1, P + 2])
    es = run(tmp_path, [("mgsm-es-0001", out, [prefill, step])])["by_language"]["es"]
    assert es["steps"] == 1
    assert es["token_agreement"] == 1.0


def test_no_word_candidates_are_not_the_same_word(tmp_path):
    # "." and the stop token are both no-word: they must not count as a same-word pair
    out = ids("Ġcasa", ".", "<|im_end|>")
    pos = [P, P + 1, P + 2]
    steps = [decode_step(0, pos, out, pos)]
    es = run(tmp_path, [("mgsm-es-0001", out, steps)])["by_language"]["es"]
    assert es["pair_agreement"] == 1.0 and es["wrong_join"] == 0


def test_left_context_from_earlier_steps(tmp_path):
    # " ab" revealed at step 0; step 1 predicts "uela" at P + 1 next to it and joins
    out = ids("Ġab", "uela", "Ġde", "<|im_end|>")
    steps = [
        decode_step(0, [P, P + 1, P + 2], ids("Ġab", "Ġvaca", "Ġde"), [P]),
        decode_step(
            1, [P + 1, P + 2, P + 3], ids("uela", "Ġde", "<|im_end|>"), [P + 1, P + 2, P + 3]
        ),
    ]
    report = run(tmp_path, [("mgsm-es-0001", out, steps)])
    es = report["by_language"]["es"]
    # step 0: pairs (0,1) truth same, R3 split -> wrong split; step 1: all agree
    assert es["wrong_split"] == 1 and es["wrong_join"] == 0
    assert es["steps_conflict_changed"] == 1 and es["steps_multi"] == 2


def test_candidates_past_the_output_are_excluded(tmp_path):
    out = ids("Ġcasa", "<|im_end|>")
    pos = [P, P + 1, P + 2]
    steps = [decode_step(0, pos, ids("Ġcasa", "<|im_end|>", "roja"), pos)]
    es = run(tmp_path, [("mgsm-es-0001", out, steps)])["by_language"]["es"]
    assert es["candidates"] == 2 and es["candidates_past_output"] == 1
    assert es["pairs"] == 1


def test_per_language_split(tmp_path):
    out = ids("Ġcasa", "Ġroja", "<|im_end|>")
    good = [decode_step(0, [P, P + 1, P + 2], out, [P, P + 1, P + 2])]
    bad = [decode_step(0, [P, P + 1, P + 2], ids("Ġcasa", "roja", "<|im_end|>"), [P, P + 1, P + 2])]
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    rows = [{"id": "item-a", "lang": "es"}, {"id": "item-b", "lang": "en"}]
    (datasets / "pilot.jsonl").write_text("\n".join(json.dumps(r) for r in rows), "utf-8")
    run_dir = write_run(
        tmp_path / "r1",
        [("item-a", out, good), ("item-b", out, bad), ("other", out, good)],
        dataset="pilot",
    )
    report = word_rule_agreement([run_dir], TABLE, TOK, datasets_dir=datasets)
    langs = report["by_language"]
    assert set(langs) == {"es", "en", "unknown"}
    assert langs["es"]["wrong_join"] == 0 and langs["es"]["samples"] == 1
    assert langs["en"]["wrong_join"] == 1
    assert langs["unknown"]["samples"] == 1
    # without the dataset file and no -es-/-en- in the ids, everything is unknown
    report = word_rule_agreement([run_dir], TABLE, TOK, datasets_dir=tmp_path / "none")
    assert set(report["by_language"]) == {"unknown"}


def test_sample_without_top_ids_is_skipped(tmp_path):
    out = ids("Ġcasa", "<|im_end|>")
    step = decode_step(0, [P, P + 1], out, [P])
    step = StepRecord(**{**step.__dict__, "top_ids": ((), ()), "top_p": ((), ())})
    report = run(tmp_path, [("mgsm-es-0001", out, [step])])
    es = report["by_language"]["es"]
    assert es["steps_skipped_no_top1"] == 1 and es["pairs"] == 0


def load_cli():
    spec = importlib.util.spec_from_file_location(
        "word_rule_agreement_cli",
        Path(__file__).resolve().parents[2] / "scripts" / "word_rule_agreement.py",
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_cli_prints_and_writes_json(tmp_path, capsys):
    cli = load_cli()

    out = ids("Ġcasa", "Ġroja", "<|im_end|>")
    run_dir = write_run(
        tmp_path / "r1", [("mgsm-es-0001", out, [decode_step(0, [P, P + 1], out[:2], [P, P + 1])])]
    )
    target = tmp_path / "out" / "agree.json"
    code = cli.main(
        ["--runs", str(run_dir), "--json", str(target)],
        resources=lambda manifest: (TABLE, TOK),
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "es" in text and "pair_agreement" in text
    data = json.loads(target.read_text("utf-8"))
    assert data["models"]["qwen3-0.6b-mdlm@" + "0" * 40]["by_language"]["es"]["pairs"] == 1


def test_cli_rejects_missing_run(tmp_path):
    cli = load_cli()

    with pytest.raises(SystemExit):
        cli.main(["--runs", str(tmp_path / "missing")], resources=lambda manifest: (TABLE, TOK))


def test_sample_dirs_is_the_metrics_one_and_skips_in_flight_tmp(tmp_path):
    from dllm_planners.analysis import word_rule_agreement as wra
    from dllm_planners.metrics import broken_words

    assert wra.sample_dirs is broken_words.sample_dirs
    for name in ("s1", "s1.tmp", "s2"):
        (tmp_path / "samples" / name).mkdir(parents=True)
        (tmp_path / "samples" / name / "result.json").write_text("{}", encoding="utf-8")
    (tmp_path / "samples" / "s3").mkdir()  # no result.json: not finished
    assert [d.name for d in wra.sample_dirs(tmp_path)] == ["s1", "s2"]
