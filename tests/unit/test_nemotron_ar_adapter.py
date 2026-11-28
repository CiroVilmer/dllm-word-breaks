"""Nemotron same-weights AR adapter on the stub (CPU, no weights).

The loop (NemotronARAdapter + TopK(k=1) + OneSlotWindow) must reproduce a greedy reference that
recomputes the whole sequence with diffusion off at every step, make one prefill plus one forward
per later token, run every forward with diffusion off and leave every layer's flag as it was."""

from dataclasses import replace

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import REASON_PREFILL_ARGMAX, Counters, DecodeState, Window
from dllm_planners.decoding.windows import OneSlotWindow
from dllm_planners.models.nemotron import STOP_ID
from dllm_planners.models.nemotron_ar import NemotronARAdapter
from dllm_planners.runs import PROFILES, RunConfig, resolve_defaults, validate_config
from tests.support.stub_nemotron import StubNemotronModel

KEY = "nemotron-labs-diffusion-3b-ar"
N = 12


def prompt(seed=0, n=7, vocab=128):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(12, vocab, (n,), generator=gen)


def flags(m):
    return [layer.self_attn.diffusion_lm for layer in m.encoder.layers]


def reference(model, ids, n, stop_ids, *, mode=False):
    """Greedy, the whole sequence recomputed without a cache at every step."""
    seq = ids.tolist()
    saved = flags(model)
    for layer in model.encoder.layers:
        layer.self_attn.diffusion_lm = mode
    try:
        for _ in range(n):
            x = torch.tensor([seq])
            pos = torch.arange(len(seq))
            out = model.encoder(
                input_ids=x, position_ids=pos.unsqueeze(0), cache_position=pos, use_cache=False
            )
            seq.append(int(model.diffusion_head(out.last_hidden_state[:, -1:, :]).argmax()))
            if seq[-1] in stop_ids:
                break
    finally:
        for layer, value in zip(model.encoder.layers, saved, strict=True):
            layer.self_attn.diffusion_lm = value
        model.encoder_calls.clear()
    return seq


def run_loop(model, ids, stop_ids, n=N):
    adapter = NemotronARAdapter(model, stop_ids=stop_ids)
    stop = StopPolicy(stop_ids=stop_ids, mask_id=adapter.spec.mask_id, early_exit=True)
    return decode(adapter, build_planner("top-k", k=1), OneSlotWindow(), stop, ids, n)


def absent_stop(model, ids):
    free = reference(model, ids, N, ())[len(ids) :]
    return next(i for i in range(1, model.vocab) if i not in free)


@pytest.mark.parametrize("start_mode", [True, False])
def test_matches_greedy_reference_and_restores_flags(start_mode):
    model = StubNemotronModel(n_layers=3, diffusion_lm=start_mode)
    ids = prompt()
    stop = (absent_stop(model, ids),)
    result = run_loop(model, ids, stop)
    assert list(result.output_ids) == reference(model, ids, N, stop)
    assert result.stopped_by == "length"
    assert flags(model) == [start_mode] * 3


def test_wrong_mode_is_visible_through_outputs():
    """Sanity check of the stub: diffusion on gives other tokens, so the parity above shows that
    the adapter switched the mode off."""
    model = StubNemotronModel()
    ids = prompt()
    assert reference(model, ids, N, ()) != reference(model, ids, N, (), mode=True)


def test_one_forward_per_token_with_prefill_forcing_the_first():
    model = StubNemotronModel(diffusion_lm=True)
    ids = prompt()
    stop = (absent_stop(model, ids),)
    result = run_loop(model, ids, stop)
    assert result.n_generated == N
    assert result.counters.nfe_by_role == {"prefill": 1, "decode": N - 1}
    calls = model.encoder_calls
    assert len(calls) == N
    assert calls[0] == {"mode": False, "q_len": len(ids), "past_len": 0}
    assert calls[1:] == [
        {"mode": False, "q_len": 1, "past_len": len(ids) + i} for i in range(N - 1)
    ]
    first = result.steps[0]
    assert first.role == "prefill"
    assert (first.chosen, first.why) == ((len(ids),), (REASON_PREFILL_ARGMAX,))
    assert first.tok == (int(result.output_ids[len(ids)]),)


def test_stops_on_the_first_stop_id():
    model = StubNemotronModel()
    for seed in range(16):
        ids = prompt(seed=seed)
        free = reference(model, ids, N, ())[len(ids) :]
        if free[3] not in free[:3]:
            break
    else:
        pytest.fail("no prompt with a fresh token at step 4")
    result = run_loop(model, ids, (free[3],))
    assert list(result.output_ids) == reference(model, ids, N, (free[3],))
    assert result.n_generated == 4 and result.stopped_by == "stop_token"
    assert result.counters.nfe_total == 4


def test_flags_restored_when_a_forward_raises():
    model = StubNemotronModel(n_layers=2, diffusion_lm=True)
    adapter = NemotronARAdapter(model, stop_ids=(STOP_ID,))

    def boom(hidden):
        raise RuntimeError("head failed")

    model.diffusion_head = boom
    with pytest.raises(RuntimeError, match="head failed"):
        adapter.prefill(prompt())
    assert flags(model) == [True, True]


def test_spec_and_sentinel():
    model = StubNemotronModel()
    adapter = NemotronARAdapter(model, stop_ids=(STOP_ID,))
    assert adapter.spec.mask_id == model.vocab  # outside the logit range, never an argmax
    assert adapter.spec.stop_ids == (STOP_ID,)
    assert adapter.spec.native_block is None and adapter.spec.logit_shift is True
    record = adapter.decoding_record(64)
    assert record["max_new_tokens"] == 64 and record["eos_token_id"] == [STOP_ID]
    assert record["do_sample"] is False and record["diffusion_lm"] is False


def test_refuses_to_feed_the_sentinel_or_a_stale_cache():
    model = StubNemotronModel()
    adapter = NemotronARAdapter(model, stop_ids=(STOP_ID,))
    ids = prompt()
    pre = adapter.prefill(ids)
    tokens = torch.cat([ids, torch.tensor([pre.forced[0].token, adapter.spec.mask_id])])
    state = DecodeState(tokens=tokens, prompt_len=len(ids), cache=pre.cache, counters=Counters())
    n = len(ids)
    adapter.forward_window(state, Window(n + 1, n + 2, n + 1, n + 2, n + 1))
    # the cache now holds n + 1 tokens: the same slot again is refused
    with pytest.raises(ValueError, match="cache holds"):
        adapter.forward_window(state, Window(n + 1, n + 2, n + 1, n + 2, n + 1))
    sentinel = replace(state, tokens=torch.cat([ids, torch.tensor([adapter.spec.mask_id] * 2)]))
    with pytest.raises(ValueError, match="sentinel"):
        adapter.forward_window(sentinel, Window(n + 1, n + 2, n + 1, n + 2, n + 1))


def test_profile_routes_through_the_nemotron_loader():
    from dllm_planners.models.nemotron_ar import load_nemotron_ar
    from dllm_planners.runs.profiles import NEMOTRON_AR_PROFILE

    assert PROFILES[KEY] is NEMOTRON_AR_PROFILE
    assert NEMOTRON_AR_PROFILE.loader is load_nemotron_ar
    from dllm_planners.models.nemotron_batch import load_nemotron_ar_batch

    assert NEMOTRON_AR_PROFILE.autoregressive
    assert NEMOTRON_AR_PROFILE.batch_loader is load_nemotron_ar_batch
    assert isinstance(NEMOTRON_AR_PROFILE.make_windows(), OneSlotWindow)
    cfg = resolve_defaults(RunConfig(model=KEY))
    assert cfg.pairs_with == "nemotron-labs-diffusion-3b"
    assert (cfg.planner, cfg.k) == ("topk", 1)
    assert validate_config(cfg) == []
    assert NEMOTRON_AR_PROFILE.loader_kwargs(cfg) == {"pair": "nemotron-labs-diffusion-3b"}
    adapter = NemotronARAdapter(StubNemotronModel(), stop_ids=(STOP_ID,))
    policy = NEMOTRON_AR_PROFILE.make_stop(adapter)
    assert tuple(policy.stop_ids) == (STOP_ID,) and policy.early_exit is True


@pytest.mark.parametrize(
    "fields",
    [
        {"engine": "hf-generate", "batch_size": 16},
        {"engine": "hf-generate", "batch_size": 1},
    ],
)
def test_profile_refuses_hf_generate(fields):
    """The remote `generate` is the block-diffusion one: no hf-generate engine."""
    cfg = replace(resolve_defaults(RunConfig(model=KEY)), **fields)
    problems = validate_config(cfg)
    assert len(problems) == 1 and "--engine" in problems[0], problems


def test_profile_accepts_the_batched_engine():
    """Plan Task 5: the bench dispatches batched AR cells to the Nemotron batch decoder."""
    cfg = replace(resolve_defaults(RunConfig(model=KEY)), engine="batched", batch_size=16)
    assert validate_config(cfg) == []


def test_profile_still_runs_the_ar_pair_checks():
    cfg = RunConfig(model=KEY, pairs_with="qwen3-0.6b-mdlm")
    [problem] = validate_config(cfg)
    assert "--pairs-with" in problem


def test_loader_uses_load_nemotron_and_the_pair_stop_set(monkeypatch):
    from dllm_planners.models import nemotron_ar
    from dllm_planners.models.registry import get_entry

    seen = {}

    def fake_load(entry, dtype, *, device="cuda"):
        seen.update(entry=entry, dtype=dtype, device=device)
        return StubNemotronModel(), object()

    monkeypatch.setattr(nemotron_ar, "load_nemotron", fake_load)
    entry = get_entry(KEY)
    adapter, _ = nemotron_ar.load_nemotron_ar(
        entry, torch.bfloat16, device="cpu", pair="nemotron-labs-diffusion-3b"
    )
    assert seen == {"entry": entry, "dtype": torch.bfloat16, "device": "cpu"}
    assert adapter.spec.stop_ids == (STOP_ID,)
    assert adapter.spec.name == entry["hf_id"]
