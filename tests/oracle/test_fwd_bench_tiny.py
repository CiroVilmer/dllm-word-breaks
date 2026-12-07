"""The denoise-forward microbenchmark (`analysis/fwd_bench.py`) and the decoder's `on_denoise`
hook on the tiny random-weight Nemotron-Labs-Diffusion built from the REAL remote code of the
pinned revision (CPU, fp32, a nonzero LoRA): a read-only observer and the bench's observer
(forwards under every LoRA impl, row-alone and compacted forwards) change nothing in the decode
and leave `peft-fp32` and the batch key-padding mask in place after every call, also when a
forward inside them raises; a fidelity state that runs out of memory is logged and skipped;
fidelity states spread over the blocks; a snapshot replayed reproduces the decoder's own logits
for that forward exactly (same batch composition) and a slice or a compacted subset of its rows
within float noise; the timing rows carry every policy (`full`, `slice`, `compact`, `gather`,
`masked` checked against the mask the model really saw); near-tau counts only the candidates PARD
reads; the whole bench runs end to end, writes every file incrementally and records a failure in
the manifest. The tiny-model tests are skipped when the pinned revision's config and code are not
in the local HF cache. Random weights check mechanics, not quality or speed.

The decode without an observer is pinned by `test_nemotron_tiny_batch.py` and
`test_nemotron_tiny_decode_rows.py` (every decode there runs with `on_denoise` unset), so no test
here compares the default against an explicit `None`.
"""

import csv
import json
from types import SimpleNamespace

import pytest
import torch

from dllm_planners.analysis import fwd_bench as FB
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.models import nemotron_batch as NB
from dllm_planners.models.nemotron_attention import KEY_PADDING_ATTR, padded_attention
from dllm_planners.models.nemotron_batch import NemotronBatchAdapter, decode_batch_nemotron
from dllm_planners.models.nemotron_lora import LORA_IMPLS, lora_impl, set_lora_impl
from tests.oracle.test_nemotron_tiny_batch import rand_prompt
from tests.oracle.test_nemotron_tiny_decode_rows import LENGTHS, MAX_NEW, assert_same_rows
from tests.support.tiny_nemotron import tiny_base, with_lora

TAU = 0.5  # as test_nemotron_tiny_decode_rows: slow rows wait, so some forwards have inactive rows
SEEDS = [101, 202, 303, 404, 505, 606]
FAKE_GPU = {"sm_mhz": 1500, "power_w": 70.5, "temp_c": 61, "throttle": "0x0"}


def pard():
    return build_planner("threshold-prefix", tau=TAU)


@pytest.fixture(scope="module")
def lora():
    _, bare = with_lora()
    return bare


@pytest.fixture(scope="module")
def prompts():
    return [rand_prompt(n, seed=11) for n in LENGTHS]


def decode(model, prompts, **kw):
    return decode_batch_nemotron(
        model, prompts, MAX_NEW, mode="diffusion", planner=pard(), seeds=SEEDS, **kw
    )


def inputs(prompts, **kw):
    return FB.BenchInputs(
        key="tiny-ft",
        base_key="tiny-base",
        item_ids=[f"item-{i}" for i in range(len(prompts))],
        prompts=prompts,
        seeds=SEEDS,
        cell_seed=0,
        max_new_tokens=MAX_NEW,
        tau=TAU,
        conf_scale=1.0,
        planner_factory=pard,
        **kw,
    )


def attn_mask(model):
    return getattr(model.encoder.layers[0].self_attn, KEY_PADDING_ATTR, None)


def tiny_describe(key):
    """The registry identity of the tiny keys: `tiny-ft` is an adapter of `tiny-base`."""
    return {"hf_id": key, **({"adapter_of": "tiny-base"} if key == "tiny-ft" else {})}


def tiny_adapter_loader(lora):
    loaded = []

    def load_model(key):
        loaded.append(key)
        model = lora if key == "tiny-ft" else tiny_base()
        return NemotronBatchAdapter(model, mode="diffusion")

    return loaded, load_model


# ---------------------------------------------------------------- the hook


def test_a_reading_observer_changes_nothing(lora, prompts):
    ref = decode(lora, prompts)
    seen = []

    def read(call):
        assert call.model is lora and call.bs == call.be - 32
        assert call.block.shape == (call.n_live, 32) == call.positions.shape
        assert call.keep.shape[0] == call.n_live and call.cache.get_seq_length() == call.bs
        assert len(call.active) == call.n_live and call.fed == tuple(range(call.n_live))
        for i in range(call.n_live):
            canvas = call.canvas(i)
            assert canvas.shape[0] == call.be - call.pad(i)
            assert call.prompt_len(i) == len(prompts[call.alive[i]])
            assert call.seed(i) == SEEDS[call.alive[i]]
            assert call.window(i).start == call.bs - call.pad(i)
            call.counters(i)
            call.decode_state(i)
        seen.append(call.fwd)

    assert_same_rows(decode(lora, prompts, on_denoise=read), ref)
    assert seen and seen == sorted(seen)


def test_ar_mode_refuses_on_denoise():
    with pytest.raises(ValueError, match="on_denoise"):
        decode_batch_nemotron(
            tiny_base(), [rand_prompt(9)], 32, mode="ar", on_denoise=lambda call: None
        )


def test_bench_observer_changes_nothing_and_restores_impl_and_mask(lora, prompts):
    ref = decode(lora, prompts)
    settings = FB.Settings(impls=LORA_IMPLS, ctx=(50, 92), fidelity_every=1, fidelity_max=10**6)
    obs = FB.Observer(inputs(prompts), settings)
    checks = []

    def wrapped(call):
        mask = attn_mask(lora)
        obs(call)
        assert lora_impl(lora) == "peft-fp32"
        assert attn_mask(lora) is mask  # the batch's own mask object, restored
        checks.append(call.fwd)

    assert_same_rows(decode(lora, prompts, on_denoise=wrapped), ref)
    assert obs.n_states == obs.n_calls == len(checks) > 0
    assert {r["impl"] for r in obs.decisions if r["comparison"] == FB.CMP_IMPL} == set(LORA_IMPLS)
    assert {r["comparison"] for r in obs.decisions} == {FB.CMP_IMPL, FB.CMP_ROW_ALONE}
    assert obs.compaction, "no sampled state had an inactive row"
    assert [s.targets for s in obs.snapshots] == [[50], [92]]
    assert obs.decode_info["softmax_dtype"] and obs.decode_info["decode_rows"] == "all"


@pytest.mark.parametrize("where", ["impl", "compact"])
def test_a_forward_that_raises_in_the_observer_restores_impl_and_mask(lora, prompts, where):
    """`impl`: the forward under a non-reference impl raises; `compact`: any forward on fewer
    rows than the live batch raises (inside `only_rows`). The impl and the mask come back, and the
    decode goes on unchanged."""
    ref = decode(lora, prompts)
    settings = FB.Settings(impls=LORA_IMPLS, ctx=(50,), fidelity_every=1, fidelity_max=10**6)
    obs = FB.Observer(inputs(prompts), settings)
    n_live = [0]

    def boom(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        if where == "impl" and lora_impl(lora) != "peft-fp32":
            raise RuntimeError("boom")
        if where == "compact" and hidden.shape[0] < n_live[0]:
            raise RuntimeError("boom")

    raised = []

    def wrapped(call):
        n_live[0] = call.n_live
        mask = attn_mask(lora)
        with pytest.raises(RuntimeError, match="boom"):
            obs(call)
        raised.append(call.fwd)
        assert lora_impl(lora) == "peft-fp32"
        assert attn_mask(lora) is mask
        assert not obs.decisions or all(r["state"] != obs.n_states for r in obs.decisions)

    handle = lora.encoder.layers[0].register_forward_pre_hook(boom, with_kwargs=True)
    try:
        assert_same_rows(decode(lora, prompts, on_denoise=wrapped), ref)
    finally:
        handle.remove()
    assert raised and obs.n_ok == 0 and not obs.decisions  # a failed state adds no records


def test_an_out_of_memory_state_is_logged_and_skipped(lora, prompts):
    ref = decode(lora, prompts)
    settings = FB.Settings(impls=LORA_IMPLS, ctx=(50,), fidelity_every=1, fidelity_max=10**6)

    def set_impl(model, impl):
        if impl == "peft-bf16" and obs.n_states == 1:
            raise torch.OutOfMemoryError("CUDA out of memory (test)")
        set_lora_impl(model, impl)

    obs = FB.Observer(inputs(prompts), settings, set_impl=set_impl)

    def wrapped(call):
        obs(call)
        assert lora_impl(lora) == "peft-fp32"

    assert_same_rows(decode(lora, prompts, on_denoise=wrapped), ref)
    assert [e["state"] for e in obs.errors] == [1] and "out of memory" in obs.errors[0]["error"]
    assert obs.n_states == obs.n_calls and obs.n_ok == obs.n_states - 1
    assert 1 not in {r["state"] for r in obs.decisions} and {r["state"] for r in obs.decisions}


def test_fidelity_states_spread_over_the_blocks(lora, prompts):
    settings = FB.Settings(impls=("peft-fp32",), ctx=(50,), fidelity_every=1, fidelity_max=2)
    obs = FB.Observer(inputs(prompts), settings)
    decode(lora, prompts, on_denoise=obs)
    # 2 blocks, 2 states: one per block (at its first denoise forward), not the first two forwards
    assert obs.plan == {"n_blocks": 2, "block_stride": 1, "sampled_blocks": 2, "quota_per_block": 1}
    assert obs.states_by_block == {0: 1, 1: 1}
    assert {r["block"] for r in obs.decisions} == {0, 1}
    assert obs.n_states == obs.n_ok == 2


def test_fidelity_plan():
    plan = FB.fidelity_plan
    assert plan(8, FB.Settings(fidelity_max=40)) == {
        "n_blocks": 8,
        "block_stride": 1,
        "sampled_blocks": 8,
        "quota_per_block": 5,
    }
    assert plan(8, FB.Settings(fidelity_max=4)) == {
        "n_blocks": 8,
        "block_stride": 2,
        "sampled_blocks": 4,
        "quota_per_block": 1,
    }
    assert plan(8, FB.Settings(fidelity_max=3)) == {
        "n_blocks": 8,
        "block_stride": 3,
        "sampled_blocks": 3,
        "quota_per_block": 1,
    }
    assert plan(8, FB.Settings(fidelity_max=0))["quota_per_block"] == 0


# ---------------------------------------------------------------- snapshots, fidelity, near-tau


def test_snapshot_replay_reproduces_the_decoders_logits(lora, prompts, monkeypatch):
    settings = FB.Settings(ctx=(50, 92, 124), fidelity_max=0)
    obs = FB.Observer(inputs(prompts), settings)
    real = NB._denoise_logits
    calls = []

    def spy(model, batch, bs, be, fed):
        logits = real(model, batch, bs, be, fed)
        calls.append(logits.clone())
        return logits

    monkeypatch.setattr(NB, "_denoise_logits", spy)
    decode(lora, prompts, on_denoise=obs)
    monkeypatch.setattr(NB, "_denoise_logits", real)
    assert len(calls) == obs.n_calls  # no fidelity forwards: only the decoder's
    # two blocks from canvas index 60 (the longest prompt): cache lengths 60 and 92 only
    assert [(s.targets, s.ctx) for s in obs.snapshots] == [([50], 60), ([92], 92)]
    with torch.no_grad(), padded_attention(lora) as set_keep:
        for snap in obs.snapshots:
            replay = FB.Replay(snap, torch.device("cpu"))
            n = snap.n_live
            ref = calls[snap.call_index]
            # same batch composition as the decoder's call: bit-identical on CPU
            got = replay.forward(lora, replay.batch(n, set_keep))
            assert torch.equal(got, ref)
            # other compositions (a slice, a compacted subset with row 0 left out): the same rows
            # within fp32 noise (the matmul shapes differ, so not bit-identical)
            sub = replay.forward(lora, replay.batch(2, set_keep))
            torch.testing.assert_close(sub, ref[:2], atol=1e-4, rtol=1e-4)
            fed = FB.spread_rows(n, 3)
            comp = replay.forward(lora, replay.batch(n, set_keep), fed)
            torch.testing.assert_close(comp, ref[fed], atol=1e-4, rtol=1e-4)
            # the preselected subset (same rows, same mask) agrees with the compacted call
            for b in (1, 2, 3):
                rows = FB.spread_rows(n, b)
                pre = replay.subset_batch(rows, set_keep)
                assert pre.x.shape[0] == b and pre.cache.get_seq_length() == snap.ctx
                got = replay.forward(lora, pre)
                comp = replay.forward(lora, replay.batch(n, set_keep), rows)
                torch.testing.assert_close(got, comp, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(got, ref[rows], atol=1e-4, rtol=1e-4)


def test_fidelity_of_peft_fp32_against_itself_and_the_fp32_pairs(lora, prompts):
    settings = FB.Settings(impls=("peft-fp32",), fidelity_every=1, fidelity_max=10**6)
    obs = FB.Observer(inputs(prompts), settings)
    decode(lora, prompts, on_denoise=obs)
    impl = [r for r in obs.decisions if r["comparison"] == FB.CMP_IMPL]
    alone = [r for r in obs.decisions if r["comparison"] == FB.CMP_ROW_ALONE]
    assert impl and alone and obs.compaction
    for r in impl:
        assert r["same_positions"] and r["same_tokens"] and r["max_abs_logit_diff"] == 0.0
        assert r["n_ref"] == r["n_other"] >= 1
        assert r["pad"] == max(LENGTHS) - LENGTHS[r["row"]]
        assert r["margin_flip"] is None and r["margin_ref"] is not None
    for r in alone + obs.compaction:  # fp32 on CPU: the same decisions, logits within float noise
        assert r["same_positions"] and r["same_tokens"]
        assert r["max_abs_logit_diff"] <= 1e-4
    assert len({r["row"] for r in obs.compaction}) >= 2
    summary = {(s["comparison"], s["impl"]): s for s in FB.summarize(obs.decisions)}
    assert summary[(FB.CMP_IMPL, "peft-fp32")]["frac_same_decision"] == 1.0
    assert summary[(FB.CMP_ROW_ALONE, "peft-fp32")]["frac_same_decision"] == 1.0
    assert summary[(FB.CMP_IMPL, "peft-fp32")]["n_token_flips"] == 0


def fake_view(conf, pos=None, top_p=None):
    n = len(conf)
    pos = list(range(100, 100 + n)) if pos is None else pos
    top_p = top_p if top_p is not None else [[c, 0.0] for c in conf]
    return SimpleNamespace(
        conf=torch.tensor(conf),
        pos=torch.tensor(pos),
        tok=torch.arange(n),
        top_p=torch.tensor(top_p),
    )


def test_dependent_candidates_are_the_leading_run_plus_the_first_below_tau():
    dep = FB.dependent_candidates
    assert dep(torch.tensor([0.9, 0.95, 0.3, 0.99]), 0.5) == 3  # run of 2, then 0.3
    assert dep(torch.tensor([0.1, 0.99, 0.99]), 0.5) == 1  # forced leftmost: reads one candidate
    assert dep(torch.tensor([0.9, 0.8]), 0.5) == 2  # all above: no first-below candidate
    assert dep(torch.tensor([0.5, 0.9]), 0.5) == 1  # `conf > tau`: 0.5 is not above


def test_near_tau_counts_only_the_candidates_pard_reads_and_margins_are_recorded(prompts):
    obs = FB.Observer(inputs(prompts), FB.Settings())
    call = SimpleNamespace(
        block=torch.tensor([[FB.MASK_ID] * 4]),
        fwd=3,
        block_index=0,
        bs=60,
        n_live=1,
        active=(True,),
        alive=(0,),
        pad=lambda i: 7,
    )
    # run of one above tau, then 0.3; the candidate at 0.51 (index 2) is near tau but PARD does
    # not read it; the first one (0.9) is not near
    ref_view = fake_view(
        [0.9, 0.3, 0.51, 0.99], top_p=[[0.9, 0.05], [0.3, 0.29], [0.51, 0.4], [0.99, 0]]
    )
    other_view = fake_view(
        [0.9, 0.3, 0.51, 0.99], top_p=[[0.9, 0.05], [0.3, 0.29], [0.51, 0.4], [0.99, 0]]
    )
    zeros = torch.zeros(4, 3)
    out = []
    ref = ((100,), (7,), ref_view)
    other = ((100,), (8,), other_view)  # same position, a different token: a flip
    obs._record(out, call, 0, "impl", "x", ref, other, zeros, zeros)
    (rec,) = out
    assert rec["near_tau"] == 0 and rec["pad"] == 7
    assert rec["same_positions"] and not rec["same_tokens"]
    assert rec["margin_ref"] == pytest.approx(0.85) == rec["margin_other"] == rec["margin_flip"]
    # the other side's confidence at the dependent index 1 moves within 0.02 of tau
    other_view = fake_view([0.9, 0.49, 0.51, 0.99])
    out = []
    obs._record(out, call, 0, "impl", "x", ref, ((100,), (8,), other_view), zeros, zeros)
    assert out[0]["near_tau"] == 1


def test_a_row_that_flips_two_tokens_counts_two_flips_and_one_small_margin_flip():
    obs = FB.Observer(inputs(prompts=[[1, 2, 3]]), FB.Settings(near_margin=0.02))
    call = SimpleNamespace(
        block=torch.tensor([[FB.MASK_ID] * 3]),
        fwd=0,
        block_index=0,
        bs=60,
        n_live=1,
        active=(True,),
        alive=(0,),
        pad=lambda i: 0,
    )
    # positions 100 and 101 are revealed by both sides with different tokens: margins 0.01 (small)
    # and 0.6 (not); position 102 is revealed by both with the same token (no flip)
    view = fake_view(
        [0.9, 0.9, 0.9], top_p=[[0.51, 0.50], [0.7, 0.1], [0.8, 0.1]], pos=[100, 101, 102]
    )
    zeros = torch.zeros(3, 3)
    ref = ((100, 101, 102), (7, 7, 7), view)
    other = ((100, 101, 102), (8, 9, 7), view)
    out = []
    obs._record(out, call, 0, "impl", "x", ref, other, zeros, zeros)
    (rec,) = out
    assert rec["n_flips"] == 2 and rec["n_flips_small_margin"] == 1
    assert rec["margin_flip"] == pytest.approx(0.01)
    (s,) = FB.summarize(out)
    assert s["n_token_flips"] == 2 and s["n_token_flips_small_margin"] == 1


def test_spread_rows_leaves_out_row_zero_and_spreads():
    assert FB.spread_rows(6, 1) == [3]
    assert FB.spread_rows(6, 2) == [1, 5]
    assert FB.spread_rows(6, 5) == [1, 2, 3, 4, 5]
    for n in (2, 6, 13, 32):
        for b in range(1, n):
            rows = FB.spread_rows(n, b)
            assert len(rows) == b == len(set(rows)) and rows == sorted(rows)
            assert 0 not in rows and max(rows) <= n - 1
    for n, b in ((6, 6), (6, 0), (1, 1)):
        with pytest.raises(ValueError):
            FB.spread_rows(n, b)


# ---------------------------------------------------------------- timing rows


def test_timing_rows_cover_every_policy_and_masked_matches_the_real_mask(lora, prompts):
    settings = FB.Settings(
        batch_sizes=(1, 2, 4, 6, 8), ctx=(50, 92), warmup=0, repeats=1, fidelity_max=0, device="cpu"
    )
    obs = FB.Observer(inputs(prompts), settings)
    decode(lora, prompts, on_denoise=obs)
    seen = []  # the key-padding mask the first attention layer really got, forward by forward
    handle = lora.encoder.layers[0].self_attn.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(getattr(module, KEY_PADDING_ATTR, None) is None),
        with_kwargs=True,
    )
    try:
        timer_rows = FB.time_model(
            lora,
            obs.snapshots,
            settings,
            model_key="tiny-ft",
            impl="peft-fp32",
            round_idx=2,
            out_dir=None,
            profile_name=None,
            telemetry=lambda: dict(FAKE_GPU),
        )
    finally:
        handle.remove()
    assert {r["round"] for r in timer_rows} == {2}
    assert {r["policy"] for r in timer_rows} >= {"full", "slice", "compact", "subset"}
    for snap_ctx in (60, 92):
        by_policy = {}
        for r in timer_rows:
            if r["ctx_actual"] == snap_ctx:
                by_policy.setdefault(r["policy"], []).append(r["B"])
        assert by_policy["full"] == [6] and by_policy["slice"] == [1, 2, 4]
        assert by_policy["compact"] == [1, 2, 4]  # B = n has no compaction
        assert by_policy["subset"] == [1, 2, 4]
    compact = {(r["ctx_actual"], r["B"]): r for r in timer_rows if r["policy"] == "compact"}
    for r in timer_rows:
        if r["policy"] == "subset":  # the same rows, so the same mask and attention path
            twin = compact[(r["ctx_actual"], r["B"])]
            assert r["masked"] == twin["masked"] and r["n_active"] == twin["n_active"]
    for r in timer_rows:
        assert r["n_fed"] == r["B"] and r["sm_mhz"] == 1500 and r["throttle"] == "0x0"
        if r["policy"] in ("slice", "subset"):
            assert not r["gather"]  # nothing is selected inside the timed call
        if r["policy"] == "compact":
            assert r["gather"] == (
                r["B"] in (2, 4)
            )  # [3] is one row; [1, 5] and [1, 2, 4, 5] are not
    # the column against the mask the model saw: rows were timed in order, 1 forward each
    # (warmup 0, repeats 1, one target per snapshot); `masked` is "the mask was not None"
    assert len(seen) == len(timer_rows)
    assert [not none for none in seen] == [r["masked"] for r in timer_rows]
    assert any(r["masked"] for r in timer_rows)
    # a subset of rows without left padding takes the unmasked path: row 4 (the longest prompt)
    with torch.no_grad():
        seen.clear()
        handle = lora.encoder.layers[0].self_attn.register_forward_pre_hook(
            lambda module, args, kwargs: seen.append(
                getattr(module, KEY_PADDING_ATTR, None) is None
            ),
            with_kwargs=True,
        )
        try:
            with padded_attention(lora) as set_keep:
                timer = FB._Timer(lora, settings, {}, set_keep, dict, False)
                replay = FB.Replay(obs.snapshots[0], torch.device("cpu"))
                timer.run(replay, "compact", [4], 6, [4])
                timer.run(replay, "compact", [3, 4], 6, [3, 4])
        finally:
            handle.remove()
    assert [r["masked"] for r in timer.rows] == [False, True]
    assert seen == [True, False]  # the mask was None for row 4 alone, not for rows 3 and 4


# ---------------------------------------------------------------- end to end


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames), list(reader)


def run_bench(lora, prompts, tmp_path, **kw):
    loaded, load_model = tiny_adapter_loader(lora)
    settings = FB.Settings(
        impls=LORA_IMPLS,
        batch_sizes=(1, 2, 4, 6, 8),
        ctx=(50, 92),
        warmup=1,
        repeats=2,
        rounds=2,
        fidelity_every=3,
        fidelity_max=4,
        profile=True,
        device="cpu",
    )
    manifest = FB.run_fwd_bench(
        inputs(prompts, spec_path=None),
        settings,
        tmp_path,
        load_model=load_model,
        describe=tiny_describe,
        telemetry=lambda: dict(FAKE_GPU),
        clocks=lambda: {"sm_mhz": "1500"},
        args={"note": "test"},
        **kw,
    )
    return loaded, manifest


def test_the_bench_runs_end_to_end(lora, prompts, tmp_path):
    ref = NemotronBatchAdapter(lora, mode="diffusion").decode(
        [torch.tensor(p) for p in prompts],
        MAX_NEW,
        planner=pard(),
        finished_rows="keep",
        record_steps=False,
        seeds=SEEDS,
        decode_rows="all",
    )
    run_dir = tmp_path / "stored-run"
    for i, row in enumerate(ref.rows):
        if i == 2:
            continue  # a missing sample
        ids = list(row.output_ids)
        if i == 1:
            ids[3] += 1  # a differing sample
        d = run_dir / "samples" / f"item-{i}"
        d.mkdir(parents=True)
        n = row.prompt_len  # the bench stores prompt and output apart
        stored = {"prompt_ids": ids[:n], "output_ids": ids[n:]}
        (d / "result.json").write_text(json.dumps(stored), encoding="utf-8")
    out = tmp_path / "out"
    loaded, manifest = run_bench(lora, prompts, out, reference_run=run_dir)
    assert loaded == ["tiny-ft", "tiny-base"]
    assert lora_impl(lora) == "peft-fp32"
    fields, timing = read_csv(out / "timing.csv")
    assert tuple(fields) == FB.TIMING_FIELDS
    # every impl + M0, 2 rounds, 2 snapshots; per snapshot B = 1, 2, 4 (slice, compact, subset) and
    # 6 (full)
    for policy, per_snapshot in (("full", 1), ("slice", 3), ("compact", 3), ("subset", 3)):
        assert (
            len([r for r in timing if r["policy"] == policy])
            == (len(LORA_IMPLS) + 1) * 2 * 2 * per_snapshot
        )
    assert {r["B"] for r in timing if r["policy"] == "full"} == {"6"}
    assert {r["impl"] for r in timing} == set(LORA_IMPLS) | {FB.BASE_IMPL}
    assert {r["model"] for r in timing if r["impl"] == FB.BASE_IMPL} == {"tiny-base"}
    # round 1 in `impls` order, round 2 reversed (the adapter model's rows are first in the file)
    order = [(r["round"], r["impl"]) for r in timing if r["model"] == "tiny-ft"]
    seq = [k for i, k in enumerate(order) if i == 0 or k != order[i - 1]]
    assert seq == [("1", i) for i in LORA_IMPLS] + [("2", i) for i in reversed(LORA_IMPLS)]
    for r in timing:
        assert float(r["min_ms"]) <= float(r["median_ms"])
        assert float(r["p25_ms"]) <= float(r["p75_ms"])
        assert r["max_mem_gib"] == "" and r["mem_base_gib"] == ""  # CPU: no CUDA peak
        assert r["sm_mhz"] == "1500" and r["temp_c"] == "61" and r["masked"] in ("True", "False")
    for r in (r for r in timing if r["policy"] == "compact-active"):
        assert int(r["n_fed"]) == int(r["n_active"]) < 6
    for name, expected in (
        ("decisions.csv", FB.DECISION_FIELDS),
        ("compaction.csv", FB.DECISION_FIELDS),
        ("decisions_summary.csv", FB.SUMMARY_FIELDS),
        ("compaction_summary.csv", FB.SUMMARY_FIELDS),
    ):
        fields, rows = read_csv(out / name)
        assert tuple(fields) == expected
    _, decisions = read_csv(out / "decisions.csv")
    assert {r["state"] for r in decisions} == {str(i) for i in range(4)}
    assert all(r["item_id"].startswith("item-") for r in decisions)
    _, compaction_summary = read_csv(out / "compaction_summary.csv")
    assert {r["comparison"] for r in compaction_summary} == {FB.CMP_COMPACT}
    for name in [*LORA_IMPLS, "m0"]:
        assert "Self CPU" in (out / f"profile_{name}.txt").read_text(encoding="utf-8")
    on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["complete"] is True and on_disk["finished_at"] and "error" not in on_disk
    assert on_disk["batch"]["item_ids"] == [f"item-{i}" for i in range(6)]
    assert on_disk["batch"]["seeds"] == SEEDS
    assert on_disk["models"]["tiny-ft"]["hf_id"] == "tiny-ft"
    assert on_disk["git"]["sha"] and "torch" in on_disk["versions"]
    assert on_disk["ctx_not_reached"] == [] and len(on_disk["snapshots"]) == 2
    ref_info = on_disk["reference"]
    assert ref_info["fidelity_states"] == ref_info["fidelity_attempted"] == 4
    assert ref_info["fidelity_states_by_block"] == {"0": 2, "1": 2}
    assert ref_info["fidelity_errors"] == [] and ref_info["fidelity_plan"]["quota_per_block"] == 2
    assert on_disk["precision"]["model_dtype"] and on_disk["precision"]["softmax_dtype"]
    assert "torch.float32" in on_disk["precision"]["param_dtypes"]
    rt = on_disk["runtime"]
    assert rt["os"]["release"] and set(rt["sdp_backends"]) == {
        "flash",
        "mem_efficient",
        "math",
        "cudnn",
    }
    assert "cuda_matmul" in rt["tf32"] and "PYTORCH_CUDA_ALLOC_CONF" in rt["env"]
    assert rt["gpu_clocks_at_start"] == {"sm_mhz": "1500"}
    assert set(rt["code_sha256"]) == {
        "analysis/fwd_bench.py",
        "models/nemotron_batch.py",
        "models/nemotron_lora.py",
    } and all(len(v) == 64 for v in rt["code_sha256"].values())
    rr = on_disk["reference_run"]
    assert (rr["n_items"], rr["n_match"], rr["n_differ"], rr["n_missing"]) == (6, 4, 1, 1)
    assert rr["items"]["item-1"]["first_diff"] == 3 and rr["items"]["item-2"]["status"] == "missing"
    assert manifest["args"] == {"note": "test"}


def test_a_failing_run_keeps_what_it_wrote_and_records_the_error(lora, prompts, tmp_path):
    def load_model(key):
        if key == "tiny-base":
            raise RuntimeError("no room for the base model")
        return NemotronBatchAdapter(lora, mode="diffusion")

    settings = FB.Settings(
        impls=("peft-fp32",),
        batch_sizes=(1,),
        ctx=(50,),
        warmup=0,
        repeats=1,
        rounds=1,
        fidelity_max=2,
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="no room"):
        FB.run_fwd_bench(
            inputs(prompts), settings, tmp_path, load_model=load_model, describe=tiny_describe
        )
    on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["complete"] is False and "no room" in on_disk["error"]
    assert on_disk["reference"]["fidelity_states"] == 2  # written before the failing load
    _, timing = read_csv(tmp_path / "timing.csv")
    assert timing and {r["impl"] for r in timing} == {
        "peft-fp32"
    }  # the adapter model's rows stayed
    _, decisions = read_csv(tmp_path / "decisions.csv")
    assert decisions


def test_an_adapter_key_that_is_not_the_base_models_adapter_is_refused_before_any_load(
    lora, prompts, tmp_path
):
    loaded, load_model = tiny_adapter_loader(lora)

    def describe(key):  # tiny-ft is an adapter of another key (e.g. M2 vs --base-model M1)
        return {"hf_id": key, "adapter_of": "tiny-other"}

    with pytest.raises(ValueError, match="must be an adapter of --base-model tiny-base"):
        FB.run_fwd_bench(
            inputs(prompts), FB.Settings(device="cpu"), tmp_path, load_model=load_model,
            describe=describe,
        )  # fmt: skip
    assert loaded == []  # no weights loaded
    assert not (tmp_path / "timing.csv").exists()
    # a base key (no adapter_of) as --model is refused too
    with pytest.raises(ValueError, match="registry adapter_of is None"):
        FB.check_adapter_pairing("tiny-base", "tiny-base", lambda key: {"hf_id": key})
    FB.check_adapter_pairing("tiny-ft", "tiny-base", tiny_describe)  # the right pairing passes


def test_a_baseline_with_lora_layers_is_refused_before_it_is_timed(lora, prompts, tmp_path):
    def load_model(key):  # the "base" load returns a model with the adapter attached
        return NemotronBatchAdapter(lora, mode="diffusion")

    settings = FB.Settings(
        impls=("peft-fp32",), batch_sizes=(1,), ctx=(50,), warmup=0, repeats=1, rounds=1,
        fidelity_max=0, device="cpu",
    )  # fmt: skip
    with pytest.raises(RuntimeError, match="has LoRA layers"):
        FB.run_fwd_bench(
            inputs(prompts), settings, tmp_path, load_model=load_model, describe=tiny_describe
        )
    _, timing = read_csv(tmp_path / "timing.csv")
    assert {r["model"] for r in timing} == {"tiny-ft"}  # no M0 row was written
    on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["complete"] is False and "has LoRA layers" in on_disk["error"]


# ---------------------------------------------------------------- units (no model)


def test_settings_refuse_bad_values():
    FB.Settings().check()
    for bad in (
        {"impls": ("peft-fp16",)},
        {"impls": ()},
        {"impls": ("peft-fp32", "peft-fp32")},
        {"batch_sizes": (0,)},
        {"ctx": ()},
        {"repeats": 0},
        {"rounds": 0},
        {"fidelity_every": 0},
    ):
        with pytest.raises(ValueError):
            FB.Settings(**bad).check()


def test_quantiles_and_summary():
    assert FB._quantile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.5
    assert FB._stats([1.0, 2.0, 3.0]) == {
        "median_ms": 2.0,
        "p25_ms": 1.5,
        "p75_ms": 2.5,
        "min_ms": 1.0,
    }
    base = {"comparison": "impl", "impl": "x", "n_ref": 1, "n_other": 1}
    recs = [
        {**base, "state": 0, "same_positions": True, "same_tokens": True, "near_tau": 0,
         "max_abs_logit_diff": 0.1, "n_flips": 0, "n_flips_small_margin": 0},
        {**base, "state": 0, "same_positions": False, "same_tokens": False, "near_tau": 2,
         "max_abs_logit_diff": 0.3, "n_flips": 0, "n_flips_small_margin": 0},
        {**base, "state": 1, "same_positions": True, "same_tokens": False, "near_tau": 1,
         "max_abs_logit_diff": 0.2, "n_flips": 3, "n_flips_small_margin": 2},
        {**base, "state": 1, "same_positions": True, "same_tokens": False, "near_tau": 0,
         "max_abs_logit_diff": 0.2, "n_flips": 1, "n_flips_small_margin": 0},
    ]  # fmt: skip
    (s,) = FB.summarize(recs)
    assert s["n_states"] == 2 and s["n_rows"] == 4
    assert s["frac_same_decision"] == 0.25
    assert s["n_rows_near_tau"] == 2 and s["frac_same_decision_near_tau"] == 0.0
    assert s["frac_same_decision_not_near_tau"] == 0.5
    assert s["n_token_flips"] == 4 and s["n_token_flips_small_margin"] == 2  # counted per position
    assert s["max_abs_logit_diff"] == 0.3 and s["median_abs_logit_diff"] == 0.2


def test_compare_reference_run(tmp_path):
    for item, ids in (("a", [1, 2, 3]), ("b", [1, 2, 3, 4])):
        d = tmp_path / "samples" / item
        d.mkdir(parents=True)
        stored = {"prompt_ids": ids[:1], "output_ids": ids[1:]}  # the bench's layout
        (d / "result.json").write_text(json.dumps(stored), encoding="utf-8")
    got = FB.compare_reference_run(tmp_path, ["a", "b", "c"], [[1, 2, 3], [1, 2, 3], [9]])
    assert (got["n_match"], got["n_differ"], got["n_missing"]) == (1, 1, 1)
    assert got["items"]["b"] == {"status": "differ", "first_diff": 3, "n_stored": 4, "n_ours": 3}


def test_cli_refuses_without_cuda(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv = ["--spec", "x.yaml", "--model", "a", "--base-model", "b", "--out", str(tmp_path)]
    with pytest.raises(SystemExit, match="CUDA is required"):
        FB.main(argv)
