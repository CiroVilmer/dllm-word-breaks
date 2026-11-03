"""Engine `hf-generate` vs the loop engine on tiny random models (CPU, fp32, no weights).

`generate_batch` (HF `generate`, left padded, harness config, `use_model_defaults=False`) plus the
loop replay (`runner.replay_one`) must give the trace the loop engine writes: every id, string,
cost count and NFE equal; floats within 1e-6 (the two computations are not bit-identical:
max 3.7e-9 in the design probe); analytic cost equal. Batched rows must equal batch 1."""

import dataclasses

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import OneSlotWindow
from dllm_planners.models.ar import ARAdapter
from dllm_planners.models.ar_generate import (
    RowRecord,
    StepRecorder,
    cut_length,
    generate_batch,
    hf_generate,
    row_from_steps,
)
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.runner import decode_one, replay_one
from dllm_planners.speed.batching import canonical_batches, left_pad
from dllm_planners.speed.cost import KV_AR_DYNAMIC_CACHE, sample_cost
from tests.support.tiny_ar import FAMILIES, VOCAB, tiny_ar_model
from tests.support.tiny_dims import TINY_DIMS

N = 24
TIMING_KEYS = ("t_forward_ms", "t_select_ms")
LENGTHS = (3, 5, 7, 9, 12, 15, 20, 31)
TOK = FakeTokenizer(VOCAB + 1)


def prompts(lengths=LENGTHS):
    return [
        torch.randint(1, VOCAB - 1, (n,), generator=torch.Generator().manual_seed(100 + n))
        for n in lengths
    ]


def free_rows(model, ps, n=N):
    """Greedy continuations with a stop that cannot occur."""
    rows, _ = generate_batch(model, ps, stop_ids=(VOCAB + 5,), pad_id=0, max_new_tokens=n)
    return [list(r.tokens) for r in rows]


def loop_trace(model, ids, stop, n=N):
    adapter = ARAdapter(model, name="tiny", stop_ids=stop)
    return decode_one(
        adapter=adapter,
        tokenizer=TOK,
        planner=build_planner("top-k", k=1),
        windows=OneSlotWindow(),
        stop=StopPolicy(stop_ids=stop, mask_id=adapter.spec.mask_id, early_exit=True),
        prompt_ids=ids,
        prompt_text="p",
        max_new_tokens=n,
        sample_id="s0",
    )


def replay_trace(row, ids, stop, n=N, wall=0.25):
    return replay_one(
        row=row,
        name="tiny",
        stop_ids=stop,
        vocab_size=VOCAB,
        tokenizer=TOK,
        prompt_ids=ids,
        prompt_text="p",
        max_new_tokens=n,
        sample_id="s0",
        wall_s=wall,
    )


def assert_close(a, b, where="", tol=1e-6):
    """Same structure; ints, strings and bools equal; floats within tol."""
    if isinstance(a, dict):
        assert set(a) == set(b), where
        for k in a:
            assert_close(a[k], b[k], f"{where}.{k}", tol)
    elif isinstance(a, list | tuple):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_close(x, y, f"{where}[{i}]", tol)
    elif isinstance(a, float) and not isinstance(b, bool):
        assert abs(a - b) <= tol, (where, a, b)
    else:
        assert a == b, (where, a, b)


def strip_timing(steps, sample):
    rows = [{**dataclasses.asdict(s), "cost": {**s.cost}} for s in steps]
    for row in rows:
        for key in TIMING_KEYS:
            row["cost"].pop(key)
    totals = {k: v for k, v in sample["totals"].items() if k not in ("t_forward_s", "wall_s")}
    return rows, {**sample, "totals": totals}


def stops_for(model, ps):
    """A stop id that ends row 0 at step 4 (and maybe other rows elsewhere)."""
    free = free_rows(model, ps)
    return (free[0][3],), free


@pytest.mark.parametrize("family", FAMILIES)
def test_generate_path_trace_matches_loop(family):
    model = tiny_ar_model(family)
    ps = prompts()
    stop, _ = stops_for(model, ps)
    rows, _ = generate_batch(model, ps[:1], stop_ids=stop, pad_id=0, max_new_tokens=N)
    for ids in ps:
        rows, _ = generate_batch(model, [ids], stop_ids=stop, pad_id=0, max_new_tokens=N)
        loop_res, loop_sample = loop_trace(model, ids, stop)
        rep_res, rep_sample = replay_trace(rows[0], ids, stop)
        assert rep_res.output_ids == loop_res.output_ids
        assert rep_res.stopped_by == loop_res.stopped_by
        assert dict(rep_res.counters.nfe_by_role) == dict(loop_res.counters.nfe_by_role)
        assert_close(
            strip_timing(rep_res.steps, rep_sample), strip_timing(loop_res.steps, loop_sample)
        )
        loop_rows = [dataclasses.asdict(s) for s in loop_res.steps]
        rep_rows = [dataclasses.asdict(s) for s in rep_res.steps]
        a = sample_cost(loop_rows, loop_sample, TINY_DIMS, KV_AR_DYNAMIC_CACHE, stop)
        b = sample_cost(rep_rows, rep_sample, TINY_DIMS, KV_AR_DYNAMIC_CACHE, stop)
        assert (a.flops, a.bytes, a.n_forwards) == (b.flops, b.bytes, b.n_forwards)


def test_replay_timing_fields():
    model = tiny_ar_model("qwen2")
    ids = prompts()[2]
    rows, wall = generate_batch(model, [ids], stop_ids=(VOCAB + 5,), pad_id=0, max_new_tokens=8)
    assert wall > 0
    res, sample = replay_trace(rows[0], ids, (VOCAB + 5,), n=8, wall=0.125)
    assert all(s.cost["t_forward_ms"] == 0.0 and s.cost["t_select_ms"] == 0.0 for s in res.steps)
    assert sample["totals"]["wall_s"] == sample["totals"]["t_forward_s"] == 0.125
    assert sample["totals"]["nfe_total"] == 8 and sample["stopped_by"] == "length"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("attn", [None, "eager"])
def test_generate_batched_left_pad_matches_b1(family, attn):
    """Rows stopping at their first token, mid way and at the cap; a short last batch."""
    model = tiny_ar_model(family, attn_implementation=attn)
    ps = prompts()
    free = free_rows(model, [ps[0]])[0]
    stop = (free[0], free[5])  # row 0 stops at its first token; others wherever these occur
    single = [
        generate_batch(model, [p], stop_ids=stop, pad_id=0, max_new_tokens=N)[0][0] for p in ps
    ]
    assert single[0].tokens == (free[0],)
    assert any(len(r.tokens) == N for r in single), "no row reached the cap"
    for b in (2, 3, 4, 8):
        rows = []
        for i in range(0, len(ps), b):  # b = 3: the last batch holds 2
            rows += generate_batch(model, ps[i : i + b], stop_ids=stop, pad_id=0, max_new_tokens=N)[
                0
            ]
        assert [r.tokens for r in rows] == [r.tokens for r in single], b
        for r, s in zip(rows, single, strict=True):
            assert_close(r.conf, s.conf)
            assert_close(r.top_ids, s.top_ids)


@pytest.mark.parametrize("family", ["qwen2", "llama"])
def test_pad_is_stop_and_pad_is_content(family):
    """The cut is by position: a pad id inside the stop set (Dream's 151643, Llama's 128009) and a
    pad id that is a content token of this pair (151643 for the Fast-dLLM pair) both work."""
    model = tiny_ar_model(family)
    ps = prompts()
    free = free_rows(model, ps)
    stop = (free[0][3],)
    content = next(t for row in free[1:] for t in row[:6] if t not in stop)
    reference = [
        generate_batch(model, [p], stop_ids=stop, pad_id=0, max_new_tokens=N)[0][0].tokens
        for p in ps
    ]
    for pad in (stop[0], content):
        rows, _ = generate_batch(model, ps, stop_ids=stop, pad_id=pad, max_new_tokens=N)
        assert [r.tokens for r in rows] == reference, pad
    assert any(content in r for r in reference), "the content pad never occurs: test is blind"


@pytest.mark.parametrize("family", ["qwen2", "llama"])
def test_model_eos_does_not_leak(family):
    """The model's generation_config eos list (Qwen: [151645, 151643]) must not end a row of a
    cell whose stop set is only the first id (the Fast-dLLM pair), with either transformers
    version recorded in the model's config."""
    for version in ("4.37.0", "4.57.6"):
        model = tiny_ar_model(family)
        ps = prompts()
        free = free_rows(model, ps)
        b = free[0][2]
        a = next(t for t in range(1, VOCAB) if t not in free[0] and t != b)
        reference = [r[: cut_length(r, (a,))] for r in free]
        model.generation_config.eos_token_id = [a, b]
        model.generation_config.pad_token_id = b
        model.generation_config.transformers_version = version
        rows, _ = generate_batch(model, ps, stop_ids=(a,), pad_id=0, max_new_tokens=N)
        assert [list(r.tokens) for r in rows] == reference
        assert b in rows[0].tokens[2:3], "row 0 stopped at the model's eos"


def test_generate_batch_generation_config_leak():
    """Negative control at the new call site: a repo `repetition_penalty` (generation_config
    written by transformers >= 4.50, so plain `generate` takes it) changes plain greedy
    `generate` and must not change `generate_batch`."""
    clean, leaky = tiny_ar_model("qwen2"), tiny_ar_model("qwen2")
    leaky.generation_config.repetition_penalty = 1.3
    leaky.generation_config.transformers_version = "4.57.6"
    ps = prompts()
    stop = (VOCAB + 5,)
    expected = generate_batch(clean, ps, stop_ids=stop, pad_id=0, max_new_tokens=N)[0]
    got = generate_batch(leaky, ps, stop_ids=stop, pad_id=0, max_new_tokens=N)[0]
    assert [r.tokens for r in got] == [r.tokens for r in expected]
    assert_close([r.conf for r in got], [r.conf for r in expected])
    from dllm_planners.models.ar import harness_generation_config

    ids, mask = left_pad(ps, 0)
    differs = 0
    with torch.no_grad():
        raw = leaky.generate(
            input_ids=ids,
            attention_mask=mask,
            generation_config=harness_generation_config(stop, 0, N),
        )[:, ids.shape[1] :].tolist()
    differs = sum(list(r) != list(e.tokens) for r, e in zip(raw, expected, strict=True))
    assert differs >= 1, "the leak never shows in plain generate: the control is blind"


@pytest.mark.parametrize("family", FAMILIES)
def test_derived_equals_direct(family):
    """Generate with stop {a}, then replay with stop {a, b}: equal to generating with {a, b},
    at batch 1 and batch 8, also when the derived row is rebuilt from the written trace."""
    model = tiny_ar_model(family)
    ps = prompts()
    free = free_rows(model, ps)
    a = free[0][3]
    b = next(t for row in free[1:] for t in row[:10] if t != a)
    changed = 0
    for batch in (1, 8):
        src, direct = [], []
        for i in range(0, len(ps), batch):
            chunk = ps[i : i + batch]
            src += generate_batch(model, chunk, stop_ids=(a,), pad_id=b, max_new_tokens=N)[0]
            direct += generate_batch(model, chunk, stop_ids=(a, b), pad_id=b, max_new_tokens=N)[0]
        for ids, s, d in zip(ps, src, direct, strict=True):
            src_res, _ = replay_trace(s, ids, (a,))
            rebuilt = row_from_steps(len(ids), [dataclasses.asdict(x) for x in src_res.steps])
            for row in (s, rebuilt):
                der_res, der_sample = replay_trace(row, ids, (a, b))
                dir_res, dir_sample = replay_trace(d, ids, (a, b))
                assert der_res.output_ids == dir_res.output_ids
                assert der_res.stopped_by == dir_res.stopped_by
                assert_close(
                    strip_timing(der_res.steps, der_sample), strip_timing(dir_res.steps, dir_sample)
                )
            changed += s.tokens != d.tokens
    assert changed >= 1, "the second stop never cut a row: the derivation is not exercised"


def test_recorder_returns_scores_unchanged_and_counts_steps():
    rec = StepRecorder(top_k=3)
    scores = torch.randn(2, 11)
    assert rec(torch.zeros(2, 4, dtype=torch.long), scores) is scores
    rec(torch.tensor([[1], [2]]), torch.randn(2, 11))
    out = rec.finish(torch.tensor([[1, 4], [2, 5]]))
    assert len(out["conf"]) == 2 and len(out["conf"][0]) == 2 and len(out["top_ids"][0][0]) == 3
    with pytest.raises(RuntimeError, match="another logits processor"):
        StepRecorder().finish(torch.tensor([[1, 2]]))


def test_hf_generate_returns_only_new_ids():
    model = tiny_ar_model("llama")
    ids, mask = left_pad(prompts()[:2], 0)
    from dllm_planners.models.ar import harness_generation_config

    new = hf_generate(model, ids, mask, harness_generation_config((VOCAB + 5,), 0, 5))
    assert new.shape == (2, 5)


def test_replay_refuses_a_row_shorter_than_its_stop_policy_needs():
    row = RowRecord(3, (5, 6), (0.5, 0.5), (1.0, 1.0), ((5,), (6,)), ((0.5,), (0.5,)))
    with pytest.raises(ValueError, match="cut at a stop"):
        replay_trace(row, torch.tensor([1, 2, 3]), (99,), n=4)


def test_canonical_batches():
    lens = {"b": 5, "a": 5, "c": 9, "d": 1, "e": 7}
    assert canonical_batches(lens, 2) == [["c", "e"], ["a", "b"], ["d"]]
    assert canonical_batches(lens, 1) == [["c"], ["e"], ["a"], ["b"], ["d"]]
    assert canonical_batches(lens, 16) == [["c", "e", "a", "b", "d"]]
    with pytest.raises(ValueError):
        canonical_batches(lens, 0)


def test_loop_decode_unchanged_reference():
    """Sanity: the reference used above is the plain loop engine."""
    model = tiny_ar_model("qwen3")
    ids = prompts()[1]
    adapter = ARAdapter(model, name="tiny", stop_ids=(VOCAB + 5,))
    res = decode(
        adapter,
        build_planner("top-k", k=1),
        OneSlotWindow(),
        StopPolicy(stop_ids=(VOCAB + 5,), mask_id=adapter.spec.mask_id),
        ids,
        6,
    )
    rows, _ = generate_batch(model, [ids], stop_ids=(VOCAB + 5,), pad_id=0, max_new_tokens=6)
    assert list(res.output_ids[len(ids) :]) == list(rows[0].tokens)
