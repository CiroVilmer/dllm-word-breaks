"""PARD commit diagnostics (D1 of the Spanish fine-tune design, §6.3) and the timing protocol of
`scripts/ft_diagnostics.py timing`. Synthetic step rows (the on-disk names of steps.jsonl), one
trace decoded by the batched Nemotron decoder on the CPU stub and serialized by `RunWriter`, the
AR-mode argmax on the stub, and fakes for the timing loop. No weights, no GPU."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from dllm_planners.analysis.commit_diag import (
    FORCED_LEFTMOST,
    TimingConfig,
    ar_agreement,
    ar_mode_argmax,
    commit_stats,
    commits,
    load_samples,
    time_configs,
    time_models,
)
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.models.nemotron import BLOCK, STOP_ID
from dllm_planners.models.nemotron_batch import decode_batch_nemotron
from dllm_planners.runner import RunWriter
from dllm_planners.trace.io import read_steps
from dllm_planners.trace.sample import build_result
from tests.integration.test_bench_nemotron_stub import Model, NemTok
from tests.support.stub_nemotron import StubNemotronModel

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ft_diagnostics.py"
P = 10  # prompt length of the synthetic samples


def script():
    spec = importlib.util.spec_from_file_location("ft_diagnostics_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses in the script look their module up
    spec.loader.exec_module(module)
    return module


def forced(pos, tok, role="prefill", reason="forced:prefill_argmax"):
    return {"role": role, "block": None, "cand": [], "conf": [], "chosen": [pos], "tok": [tok],
            "why": [reason]}  # fmt: skip


def decode_step(block_abs, cand, conf, chosen, tok, why):
    return {"role": "decode", "block": block_abs, "cand": cand, "conf": conf, "chosen": chosen,
            "tok": tok, "why": why}  # fmt: skip


def masked_from(block_abs, first, conf_first=0.5, conf_rest=0.99):
    """Candidates first..31 of a block (absolute) and their confidences."""
    cand = list(range(block_abs + first, block_abs + BLOCK))
    return cand, [conf_first] + [conf_rest] * (len(cand) - 1)


def one_block_sample():
    """Output 50 51 52 53 54 EOS (cut after the stop). Block 0 starts at P; its slot 0 is forced
    by the prefill. Three PARD commits: {1, 2}, {3} (forced leftmost) and {4, 5, 6, 7}, which
    crosses the EOS at output position 5."""
    output = [50, 51, 52, 53, 54, STOP_ID]
    steps = [forced(P, 50)]
    cand, conf = masked_from(P, 1)
    steps.append(decode_step(P, cand, conf, [P + 1, P + 2], [51, 52], ["gt_tau", "gt_tau"]))
    cand, conf = masked_from(P, 3, conf_first=0.2)
    steps.append(decode_step(P, cand, conf, [P + 3], [53], [FORCED_LEFTMOST]))
    cand, conf = masked_from(P, 4, conf_first=0.97)
    steps.append(
        decode_step(
            P,
            cand,
            conf,
            [P + 4, P + 5, P + 6, P + 7],
            [54, STOP_ID, STOP_ID, STOP_ID],
            ["gt_tau"] * 4,
        )  # fmt: skip
    )
    return steps, output


def test_commits_are_output_relative_and_cut_at_eos():
    steps, output = one_block_sample()
    got = commits(steps, P, output)
    assert [c.positions for c in got] == [(1, 2), (3,), (4, 5)]  # 6 and 7 are past the EOS
    assert [c.tokens for c in got] == [(51, 52), (53,), (54, STOP_ID)]
    assert [c.reasons for c in got] == [("gt_tau",) * 2, (FORCED_LEFTMOST,), ("gt_tau",) * 2]
    assert [c.block for c in got] == [0, 0, 0]
    assert [c.frontier for c in got] == [1, 3, 4]
    # a commit wholly past the EOS is dropped; a trace that disagrees with the output is refused
    late = decode_step(P, [P + 8], [0.99], [P + 8], [STOP_ID], ["gt_tau"])
    assert commits([*steps, late], P, output) == got
    bad = [s if s["role"] != "decode" else {**s, "tok": [7] * len(s["tok"])} for s in steps]
    with pytest.raises(ValueError, match="output"):
        commits(bad, P, output)


def test_forced_leftmost_from_reason_array():
    steps, output = one_block_sample()
    stats = commit_stats(commits(steps, P, output))
    assert stats.n_decode_steps == 3
    assert stats.forced_leftmost_rate == pytest.approx(1 / 3)
    assert stats.mean_commit_len == pytest.approx((2 + 1 + 2) / 3)
    empty = commit_stats([])
    assert empty.n_decode_steps == 0 and empty.mean_commit_len is None
    assert empty.forced_leftmost_rate is None and empty.frontier_freq == {}


def two_block_sample():
    """Block 0 (abs P): frontier 1 (conf 0.3), then frontier 3 (conf 0.95); block 1 (abs P + 32):
    frontier 1 (conf 0.5). The other candidates carry other confidences, so taking any other
    candidate's confidence fails the test."""
    output = list(range(200, 200 + 2 * BLOCK))
    steps = [forced(P, output[0])]
    cand, conf = masked_from(P, 1, conf_first=0.3, conf_rest=0.7)
    steps.append(decode_step(P, cand, conf, [P + 1, P + 2], output[1:3], ["gt_tau", "gt_tau"]))
    cand, conf = masked_from(P, 3, conf_first=0.95, conf_rest=0.1)
    rest = list(range(P + 3, P + BLOCK))
    steps.append(decode_step(P, cand, conf, rest, output[3:BLOCK], ["gt_tau"] * len(rest)))
    steps.append(forced(P + BLOCK, output[BLOCK], "commit", "forced:commit_argmax"))
    cand, conf = masked_from(P + BLOCK, 1, conf_first=0.5, conf_rest=0.2)
    rest = list(range(P + BLOCK + 1, P + 2 * BLOCK))
    steps.append(decode_step(P + BLOCK, cand, conf, rest, output[BLOCK + 1 :], ["gt_tau"] * 31))
    return steps, output


def test_frontier_frequencies_and_conf():
    steps, output = two_block_sample()
    got = commits(steps, P, output)
    assert [(c.block, c.frontier) for c in got] == [(0, 1), (0, 3), (1, 1)]
    assert [c.frontier_conf for c in got] == pytest.approx([0.3, 0.95, 0.5])
    assert got[2].positions == tuple(range(BLOCK + 1, 2 * BLOCK))
    stats = commit_stats(got)
    assert stats.frontier_freq == pytest.approx({1: 2 / 3, 3: 1 / 3})
    assert stats.frontier_conf == pytest.approx({1: 0.4, 3: 0.95})
    assert stats.mean_frontier_conf == pytest.approx((0.3 + 0.95 + 0.5) / 3)


def test_ar_agreement_split_f1_vs_later():
    steps, output = two_block_sample()
    got = commits(steps, P, output)
    ar = list(output)
    ar[2] = 999  # commit 1 (f = 1, block 0): its first token agrees, its second does not
    ar[3] = 998  # commit 2 (f = 3): disagrees at its first token
    # commit 3 (f = 1, block 1) agrees on all its 31 tokens
    stats = ar_agreement(got, ar)
    assert stats.n_commits == 3
    assert stats.frac_disagree == pytest.approx(2 / 3)
    assert stats.mean_ar_prefix == pytest.approx((1 + 0 + 31) / 3)
    assert stats.by_frontier["f1"] == pytest.approx(
        {"n": 2, "frac_disagree": 0.5, "mean_ar_prefix": 16.0}
    )
    assert stats.by_frontier["later"] == pytest.approx(
        {"n": 1, "frac_disagree": 1.0, "mean_ar_prefix": 0.0}
    )
    with pytest.raises(ValueError, match="AR argmax"):
        ar_agreement(got, ar[:10])  # shorter than the output it must cover


def stub_trace(run_dir: Path, sample_id: str = "it-a", tau: float = 0.9):
    """Decode one prompt with the batched Nemotron decoder on the CPU stub (PARD, `tau`) and write
    it through `RunWriter`, as the bench does. Returns the prompt ids."""
    prompt = list(range(2, 2 + 13))
    out = decode_batch_nemotron(
        Model(),
        [prompt],
        2 * BLOCK,
        mode="diffusion",
        planner=build_planner("threshold-prefix", tau=tau),
        record_steps=True,
    )
    row, stats = out.rows[0], out.stats[0]
    sample = build_result(
        row,
        tokenizer=NemTok(),
        sample_id=sample_id,
        prompt_text="prompt",
        special_ids=frozenset({STOP_ID}),
        batch=stats,
        batch_meta={"batch_size": 1, "batch_index": 0, "slot": 0, "finished_rows": "keep"},
    )
    RunWriter(run_dir).write_sample(sample_id, row.steps, sample)
    return prompt


def test_reads_a_real_serialized_trace(tmp_path):
    run_dir = tmp_path / "run"
    prompt = stub_trace(run_dir)
    (sample,) = load_samples(run_dir)
    assert sample.sample_id == "it-a" and sample.prompt_ids == prompt
    got = commits(sample.steps, len(sample.prompt_ids), sample.output_ids)
    assert got, "the stub decode made no PARD commit"
    # every output position is revealed exactly once: a block head by a forced (causal) reveal,
    # every other slot by one PARD commit, with the output's token
    heads = set(range(0, len(sample.output_ids), BLOCK))
    seen = [p for c in got for p in c.positions]
    assert sorted(seen) == [p for p in range(len(sample.output_ids)) if p not in heads]
    for c in got:
        assert c.tokens == tuple(sample.output_ids[p] for p in c.positions)
        assert c.positions == tuple(range(c.block * BLOCK + c.frontier, c.positions[-1] + 1))
    # PARD opens every block at frontier 1 (slot 0 is the causal seed)
    assert {c.block for c in got if c.frontier == 1} == {c.block for c in got}
    rows = [s for s in read_steps(run_dir / "samples" / "it-a") if s["role"] == "decode"]
    stats = commit_stats(got)
    n_forced = sum(FORCED_LEFTMOST in s["why"] for s in rows)
    assert stats.n_decode_steps == len(rows)
    assert stats.forced_leftmost_rate == pytest.approx(n_forced / len(rows))
    assert 0 < n_forced < len(rows), "pick a tau with both kinds of commit"


def test_ar_mode_argmax_is_the_next_token_logit_in_ar_mode():
    """One causal pass gives, at output position i, the argmax the AR mode picks after
    prompt + output[:i]: checked against a fresh pass per prefix on the stub's encoder path."""
    from transformers import DynamicCache

    model = StubNemotronModel(diffusion_lm=True)  # left in diffusion mode: the pass must switch
    prompt, output = [3, 4, 5, 6], [7, 8, 9, 10, 11]
    got = ar_mode_argmax(model, prompt, output)
    assert all(not call["mode"] for call in model.encoder_calls)
    assert all(layer.self_attn.diffusion_lm for layer in model.encoder.layers)  # restored
    want = []
    for i in range(len(output)):
        ids = torch.tensor([prompt + output[:i]])
        pos = torch.arange(ids.shape[1])
        for layer in model.encoder.layers:
            layer.self_attn.diffusion_lm = False
        hidden = model.encoder(
            ids, position_ids=pos[None], past_key_values=DynamicCache(), use_cache=True,
            cache_position=pos,
        ).last_hidden_state  # fmt: skip
        want.append(int(model.diffusion_head(hidden[0, -1]).argmax()))
    assert got == want


def test_commits_cli_with_a_fake_ar_teacher(tmp_path):
    run_dir = tmp_path / "run"
    stub_trace(run_dir, "it-a")
    stub_trace(run_dir, "it-b")
    teacher = StubNemotronModel()
    out = tmp_path / "commits.csv"
    script().run_commits([run_dir], out, teacher=teacher)
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert {r["sample_id"] for r in rows} == {"it-a", "it-b"}
    assert all(r["ar_prefix"] != "" and r["ar_disagree"] in ("0", "1") for r in rows)
    summary = list(csv.DictReader(out.with_name("commits-summary.csv").open(encoding="utf-8")))
    assert len(summary) == 1 and summary[0]["run"] == "run"
    assert int(summary[0]["n_decode_steps"]) == len(rows)
    assert summary[0]["frac_disagree"] != ""


def test_timing_runs_one_untimed_warmup_and_same_batches_per_model():
    batches = [["a", "b"], ["c", "d"], ["e"]]
    events = []
    ticks = iter(range(100))

    def load(key):
        events.append(("load", key))
        return f"handle-{key}"

    def decode(handle, key, batch):
        events.append(("decode", key, tuple(batch)))

    def sync():
        events.append(("sync",))

    def clock():
        events.append(("clock",))
        return float(next(ticks))

    rows = time_models(
        ["m0", "m1"],
        batches,
        load=load,
        decode=decode,
        release=lambda: events.append(("release",)),
        sync=sync,
        clock=clock,
    )
    assert [(r.model, r.batch_index, r.n_samples) for r in rows] == [
        (m, i, len(b)) for m in ("m0", "m1") for i, b in enumerate(batches)
    ]
    assert all(r.elapsed_s == 1.0 for r in rows)  # clock() after sync() minus clock() before it
    by_model = {m: [e[2] for e in events if e[0] == "decode" and e[1] == m] for m in ("m0", "m1")}
    # one warm-up batch (the first frozen one), then every frozen batch in order, for each model
    assert by_model["m0"] == by_model["m1"] == [("a", "b"), ("a", "b"), ("c", "d"), ("e",)]
    assert events.index(("load", "m1")) > events.index(("release",))
    # each timed batch: sync, clock, decode, sync, clock; the warm-up reads no clock
    m0 = events[events.index(("load", "m0")) + 1 : events.index(("release",))]
    first_clock = m0.index(("clock",))
    assert ("decode", "m0", ("a", "b")) in m0[:first_clock]
    assert m0[first_clock - 1 : first_clock + 4] == [
        ("sync",),
        ("clock",),
        ("decode", "m0", ("a", "b")),
        ("sync",),
        ("clock",),
    ]
    assert len({r.batch_sig for r in rows if r.batch_index == 1}) == 1
    with pytest.raises(ValueError, match="batch"):
        time_models(["m0"], [], load=load, decode=decode, sync=sync, clock=clock)


def config_events(**overrides):
    """`time_configs` fakes that log every sync, clock, decode, switch, release, load and peak
    call into one list, in call order."""
    events = []
    ticks = iter(range(100))
    impls = {}

    def clock():
        events.append(("clock",))
        return float(next(ticks))

    def read_peak():
        events.append(("read_peak",))
        return 1.5

    def decode(handle, cfg, batch):
        events.append(("decode", cfg.lora_impl, tuple(batch)))

    def set_impl(handle, impl):
        impls[handle] = impl
        events.append(("set", impl))

    kwargs = {
        "load": lambda key: events.append(("load", key)) or key,
        "decode": decode,
        "set_impl": set_impl,
        "read_impl": lambda handle: impls.get(handle, "peft-fp32"),
        "sync": lambda: events.append(("sync",)),
        "clock": clock,
        "release": lambda: events.append(("release",)),
        "reset_peak": lambda: events.append(("reset_peak",)),
        "read_peak": read_peak,
    }
    return events, kwargs | overrides


def test_time_configs_logs_the_exact_sync_clock_and_decode_sequence():
    batches = [["a", "b"], ["c"]]
    events, kwargs = config_events()
    rows = time_configs(
        [TimingConfig("m0"), TimingConfig("m0", lora_impl="fused-bf16")],
        batches,
        passes=1,
        **kwargs,
    )

    def warmup(impl):  # untimed: a decode of the first batch, then a sync; no clock, no peak
        return [("decode", impl, ("a", "b")), ("sync",)]

    def timed(impl):  # peak reset outside, then sync, clock, decode, sync, clock, peak read
        return [
            step
            for batch in batches
            for step in (
                ("reset_peak",),
                ("sync",),
                ("clock",),
                ("decode", impl, tuple(batch)),
                ("sync",),
                ("clock",),
                ("read_peak",),
            )
        ]

    assert events == (
        [("load", "m0")]
        + warmup("peft-fp32")
        + timed("peft-fp32")
        # the in-place switch, then a release outside every timer, then a warm-up (impl changed)
        + [("set", "fused-bf16"), ("release",)]
        + warmup("fused-bf16")
        + timed("fused-bf16")
        # the end: restored to peft-fp32 and released
        + [("set", "peft-fp32"), ("release",)]
    )
    assert [r.elapsed_s for r in rows] == [1.0] * 4  # clock() after sync() minus the one before
    assert [r.peak_mem_gib for r in rows] == [1.5] * 4


def test_time_configs_refusals_do_no_gpu_work():
    for passes, batches, message in (
        (0, [["a"]], "passes"),
        (1, [], "batch"),
        (1, [["a"], []], "batch"),
    ):
        events, kwargs = config_events()
        with pytest.raises(ValueError, match=message):
            time_configs([TimingConfig("m0")], batches, passes=passes, **kwargs)
        assert events == []  # no load, sync, clock, decode, switch or release
    events, kwargs = config_events()
    with pytest.raises(ValueError, match="at least one config"):
        time_configs([], [["a"]], passes=1, **kwargs)
    with pytest.raises(ValueError, match="listed twice"):
        time_configs([TimingConfig("m0")] * 2, [["a"]], passes=1, **kwargs)
    assert events == []


def test_time_configs_without_peak_hooks_records_none_and_round_trip_states_its_limit():
    from dllm_planners.analysis.commit_diag import round_trip

    events, kwargs = config_events()
    del kwargs["reset_peak"], kwargs["read_peak"]
    rows = time_configs([TimingConfig("m0")], [["a"]], passes=1, **kwargs)
    assert [r.peak_mem_gib for r in rows] == [None]
    assert "even number of passes" in round_trip.__doc__ and "[hypothesis" in round_trip.__doc__
