"""The switchable LoRA inference implementations (`set_lora_impl`) on a tiny random-weight
Nemotron built from the REAL remote code of the pinned revision (CPU, no weights): with the adapter
disabled every implementation is bit-identical to PEFT's forward (causal forwards, forced-off);
with it enabled each one is close to `peft-fp32` in fp32 and in bf16 (base in bf16, adapter in
fp32 as PEFT loads it); switching back to `peft-fp32` restores PEFT's logits and the fp32 adapter
weights bit for bit; `peft-bf16` is PEFT's own forward (class untouched) over lora_A / lora_B cast
in place to the base dtype, `peft-bf16-emulated` our own forward of the same op sequence; the
`diffusion_mode` toggle still decides when the adapter runs. Skipped when the config and code
files of the pinned revision are not in the local HF cache. Random weights check the mechanics
and the numerics of the implementations, not quality or speed.
"""

import copy
import gc
import itertools
import weakref

import pytest
import torch
from torch import nn

from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.models.nemotron import BLOCK, MASK_ID, diffusion_mode
from dllm_planners.models.nemotron_batch import decode_batch_nemotron
from dllm_planners.models.nemotron_lora import (
    LORA_IMPLS,
    AdapterError,
    adapter_forced_off,
    adapter_info,
    import_peft,
    lora_impl,
    lora_layers,
    set_lora_impl,
)
from tests.support.tiny_nemotron import VOCAB, tiny_base, with_lora

VARIANTS = LORA_IMPLS[1:]
ALPHAS = (32, 20)  # scaling alpha / r = 8 (a power of two: exact) and 5 (rounds in bf16 and fp32)
BF16_ULP = 2**-8  # half the spacing of bf16 numbers in [1, 2): the unit roundoff
DERIVED = ("_dllm_lora_a", "_dllm_lora_b", "_dllm_lora_sb", "_dllm_lora_w", "_dllm_lora_scaling")
ORIGINALS = "_dllm_lora_fp32"  # peft-bf16: the fp32 adapter tensors kept aside
IMPL_STATE = (*DERIVED, ORIGINALS)  # everything an impl may leave on a layer
MAX_NEW = 64


def tokens(n_rows: int, n: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(200, VOCAB, (n_rows, n), generator=gen)


def blocks(n_rows: int = 3, seed: int = 0) -> torch.Tensor:
    """[B, 32] denoise blocks: one context token, then masks and a few revealed tokens."""
    ids = tokens(n_rows, BLOCK, seed)
    ids[:, 1:] = torch.where(torch.rand(n_rows, BLOCK - 1) < 0.7, MASK_ID, ids[:, 1:])
    return ids


def denoise(model, ids):
    with torch.no_grad(), diffusion_mode(model, on=True):
        return model(ids, use_cache=False).logits


def causal(model, ids):
    with torch.no_grad(), diffusion_mode(model, on=False):
        return model(ids, use_cache=True, use_causal_mask=True).logits


def rel_err(got, want):
    return ((got.float() - want.float()).abs().max() / want.float().abs().max()).item()


def is_peft_class(layer) -> bool:
    return type(layer) is import_peft().tuners.lora.Linear


def record_inputs(store):
    """A forward pre-hook (returns None, so it never replaces the input) keeping each layer's
    first input in `store`."""

    def hook(module, args):
        store.setdefault(module, args[0])

    return hook


def biased_wrapper(**config):
    """(PEFT wrapper, the layer) over `Sequential(nn.Linear(16, 24, bias=True))` (nonzero LoRA)."""
    peft = import_peft()
    torch.manual_seed(5)
    cfg = peft.LoraConfig(
        r=4, lora_alpha=20, target_modules=["0"], init_lora_weights=False, **config
    )
    wrapper = peft.get_peft_model(nn.Sequential(nn.Linear(16, 24, bias=True)), cfg)
    wrapper.eval()
    return wrapper, lora_layers(wrapper)[0]


def to_bf16_with_fp32_adapter(wrapper):
    """The production dtypes: base in bf16, lora_A / lora_B in fp32 (PEFT's default
    `autocast_adapter_dtype=True`)."""
    wrapper.to(torch.bfloat16)
    for layer in lora_layers(wrapper):
        for module in (*layer.lora_A.values(), *layer.lora_B.values()):
            module.float()
    return wrapper


@pytest.mark.parametrize("impl", VARIANTS)
def test_disabled_path_is_bit_identical(impl):
    wrapper, bare = with_lora()
    ids = tokens(2, 21, seed=1)
    block = blocks()
    want_causal = causal(bare, ids)
    with adapter_forced_off(bare):
        want_off = denoise(bare, block)
    assert torch.equal(want_causal, causal(tiny_base(), ids))  # the adapter is off in causal

    set_lora_impl(wrapper, impl)  # the wrapper is accepted
    assert lora_impl(bare) == impl and lora_impl(wrapper) == impl
    assert torch.equal(causal(bare, ids), want_causal)
    with adapter_forced_off(wrapper):
        assert torch.equal(denoise(bare, block), want_off)
    # A plain call outside diffusion_mode, adapter forced off: the base model bit for bit
    with adapter_forced_off(bare), torch.no_grad():
        assert torch.equal(
            bare(ids, use_cache=False).logits, tiny_base()(ids, use_cache=False).logits
        )


@pytest.mark.parametrize("alpha", ALPHAS)
def test_layer_level_3d_input_close_to_peft_fp32(alpha):
    """Every LoRA layer, x of shape [B, 32, d_in] with B > 1 (the fused path flattens x). Tight
    fp32 bound: the worst measured over 3 input seeds is 5.8e-7 (merged-bf16, alpha 20; the other
    impls are 0 at alpha 32 and <= 1.8e-7 at alpha 20), so 2e-6 would catch a misplaced scaling."""
    _, bare = with_lora(alpha)
    gen = torch.Generator().manual_seed(3)
    for layer in lora_layers(bare):
        layer._disable_adapters = False
        x = torch.randn(3, BLOCK, layer.get_base_layer().in_features, generator=gen)
        with torch.no_grad():
            want = layer(x)
            for impl in VARIANTS:
                set_lora_impl(bare, impl)
                got = layer(x)
                assert got.shape == want.shape and got.dtype == want.dtype
                assert rel_err(got, want) < 2e-6, (impl, alpha)
            set_lora_impl(bare, "peft-fp32")
            assert torch.equal(layer(x), want)


@pytest.mark.parametrize("impl", LORA_IMPLS)
def test_layer_with_base_bias(impl):
    """A PEFT-wrapped nn.Linear(bias=True) (the tiny model has no biased linears): the bias is
    added once by every impl, 2-D and 3-D inputs, and the disabled path is `base_layer(x)`."""
    wrapper, layer = biased_wrapper()
    assert layer.get_base_layer().bias is not None and layer.get_base_layer().bias.abs().max() > 0
    gen = torch.Generator().manual_seed(7)
    xs = [torch.randn(5, 16, generator=gen), torch.randn(3, 4, 16, generator=gen)]
    with torch.no_grad():
        want = [layer(x) for x in xs]
        assert not torch.allclose(want[0], layer.get_base_layer()(xs[0]))  # the adapter is live
        set_lora_impl(wrapper, impl)
        for x, w in zip(xs, want, strict=True):
            got = layer(x)
            assert got.shape == w.shape and rel_err(got, w) < 2e-6, impl
        layer._disable_adapters = True
        assert torch.equal(layer(xs[0]), layer.get_base_layer()(xs[0]))


@pytest.mark.parametrize("alpha", ALPHAS)
def test_enabled_close_to_peft_fp32_in_fp32(alpha):
    """End-to-end logits in fp32: the worst measured over 3 block seeds is 1.2e-5 (merged-bf16,
    alpha 32; fused-bf16 and peft-bf16 are 0 there), amplified by the diffusion head (its weight is
    scaled by 40 in `tiny_base`), so the bound is 1e-4; the layer-level test above is the tight
    check."""
    wrapper, bare = with_lora(alpha)
    block = blocks(3)
    want = denoise(bare, block)
    assert not torch.allclose(want, denoise(tiny_base(), block))  # the adapter is live
    for impl in VARIANTS:
        set_lora_impl(wrapper, impl)
        got = denoise(bare, block)
        assert rel_err(got, want) < 1e-4, (impl, alpha)


@pytest.mark.parametrize("alpha", ALPHAS)
def test_enabled_close_to_peft_fp32_in_bf16(alpha):
    """Base in bf16, adapter in fp32 (production dtypes). Every LoRA layer is checked on the real
    [B, 32, d] input it received in a bf16 denoise forward: each impl stays within 4 bf16 unit
    roundoffs (4 * 2**-8 = 0.0156) of the output scale of `peft-fp32`. Measured worst over 5 input
    seeds (2-6), in units of 2**-8: 1.98 at alpha 32 (0.0078) and 3.14 at alpha 20 (0.0123,
    peft-bf16: its `* scaling` rounds in bf16); the test's seed 2 gives 1.88 and 2.24. A few
    roundings (the adapter output, the sum, the reference's own bf16 output) fit in 4. End to end
    only finiteness is asserted: on this random tiny model bf16 rounding alone moves the max logit
    by 12-43 % against the fp32 model (measured, 3 seeds), so an end-to-end tolerance would test
    noise."""
    wrapper, bare = with_lora(alpha)
    to_bf16_with_fp32_adapter(wrapper)
    layers = lora_layers(bare)
    assert layers[0].get_base_layer().weight.dtype == torch.bfloat16
    assert next(iter(layers[0].lora_A.values())).weight.dtype == torch.float32
    inputs = {}
    handles = [layer.register_forward_pre_hook(record_inputs(inputs)) for layer in layers]
    want_logits = denoise(bare, blocks(3, seed=2))
    for handle in handles:
        handle.remove()
    assert len(inputs) == len(layers) and all(x.shape[:2] == (3, BLOCK) for x in inputs.values())
    for layer in layers:
        layer._disable_adapters = False
    with torch.no_grad():
        want = {layer: layer(inputs[layer]) for layer in layers}
        for impl in VARIANTS:
            set_lora_impl(wrapper, impl)
            if impl == "peft-bf16":  # PEFT's own layer: its parameters are in the base dtype
                derived = [
                    m.weight for m in (*layers[0].lora_A.values(), *layers[0].lora_B.values())
                ]
            else:
                derived = [
                    v for k, v in vars(layers[0]).items() if k in DERIVED and torch.is_tensor(v)
                ]
            assert derived and all(t.dtype == torch.bfloat16 for t in derived)  # base dtype
            for layer in layers:
                got = layer(inputs[layer])
                assert got.dtype == torch.bfloat16
                assert rel_err(got, want[layer]) < 4 * BF16_ULP, (impl, alpha)
            got_logits = denoise(bare, blocks(3, seed=2))
            assert torch.isfinite(got_logits).all() and got_logits.shape == want_logits.shape


def test_switch_back_restores_peft_and_any_order():
    wrapper, bare = with_lora()
    block = blocks(2, seed=4)
    want = denoise(bare, block)
    per_impl = {}
    for impl in VARIANTS:
        set_lora_impl(bare, impl)
        per_impl[impl] = denoise(bare, block)
    state = {k: v.clone() for k, v in wrapper.state_dict().items()}
    for a, b in itertools.permutations(LORA_IMPLS, 2):
        set_lora_impl(wrapper, a)
        set_lora_impl(wrapper, b)
        assert lora_impl(bare) == b
        got = denoise(bare, block)
        assert torch.equal(got, want if b == "peft-fp32" else per_impl[b]), (a, b)
    set_lora_impl(wrapper, "peft-fp32")
    assert "_dllm_lora_impl" not in vars(bare)
    for layer in lora_layers(bare):
        assert is_peft_class(layer) and not any(k in vars(layer) for k in IMPL_STATE)
    assert torch.equal(denoise(bare, block), want)
    # PEFT's parameters were never modified, nor the provenance dict
    after = wrapper.state_dict()
    assert state.keys() == after.keys() and all(torch.equal(state[k], after[k]) for k in state)
    assert adapter_info(bare) is None  # with_lora does not go through attach_adapter


@pytest.mark.parametrize("impl", LORA_IMPLS)
def test_diffusion_mode_still_controls_each_impl(impl):
    """In a batched diffusion decode the enabled path runs only in bidirectional forwards; in an
    AR decode never. The overrides do not call lora_A, so the spy hooks the LoRA layers."""
    _, bare = with_lora()
    set_lora_impl(bare, impl)
    seen: list[tuple[bool, bool]] = []  # (diffusion mode, adapter enabled) per LoRA layer call
    attn = bare.encoder.layers[0].self_attn
    for layer in lora_layers(bare):
        layer.register_forward_pre_hook(
            lambda m, *_: seen.append((bool(attn.diffusion_lm), not m._disable_adapters))
        )
    prompts = [tokens(1, n, seed=6)[0].tolist() for n in (7, 40)]
    planner = build_planner("threshold-prefix", tau=0.9)
    out = decode_batch_nemotron(bare, prompts, MAX_NEW, mode="diffusion", planner=planner)
    assert len(out.rows) == 2
    assert any(mode for mode, _ in seen) and any(not mode for mode, _ in seen)
    assert all(mode == enabled for mode, enabled in seen)
    seen.clear()
    decode_batch_nemotron(bare, prompts, MAX_NEW, mode="ar")
    assert seen and not any(enabled for _, enabled in seen)
    assert not any(layer._disable_adapters for layer in lora_layers(bare))  # with_lora state back


def test_bad_arguments_refused():
    wrapper, bare = with_lora()
    with pytest.raises(ValueError, match="unknown LoRA impl"):
        set_lora_impl(bare, "fused-fp16")
    base = tiny_base()
    with pytest.raises(AdapterError, match="needs a model with LoRA layers"):
        set_lora_impl(base, "fused-bf16")
    set_lora_impl(base, "peft-fp32")  # no-op on a model without LoRA
    assert lora_impl(base) == "peft-fp32"

    wrapper.merge_adapter()
    with pytest.raises(AdapterError, match="merged"):
        set_lora_impl(bare, "merged-bf16")
    wrapper.unmerge_adapter()

    peft_cfg = wrapper.peft_config["default"]
    wrapper.add_adapter("second", peft_cfg)
    with pytest.raises(AdapterError, match="exactly one active adapter"):
        set_lora_impl(wrapper, "peft-bf16")
    assert lora_impl(bare) == "peft-fp32"  # nothing installed on refusal
    assert all(is_peft_class(layer) for layer in lora_layers(bare))
    set_lora_impl(wrapper, "peft-fp32")  # restoring PEFT never refuses

    _, other = with_lora()
    set_lora_impl(other, "fused-bf16")
    layer = lora_layers(other)[0]
    layer._disable_adapters = False
    with pytest.raises(TypeError, match="take only x"):
        layer(torch.zeros(1, 2, layer.get_base_layer().in_features), "extra")


@pytest.mark.parametrize("impl", VARIANTS)
def test_lora_bias_and_subclassed_layers_refused(impl):
    """`lora_bias=True` gives lora_B a bias the variants would ignore; a subclass of nn.Linear
    (what bitsandbytes uses) or of peft's layer is not the layer the variants were written for."""
    wrapper, layer = biased_wrapper(lora_bias=True)
    assert layer.lora_B["default"].bias is not None
    with pytest.raises(AdapterError, match="lora_bias"):
        set_lora_impl(wrapper, impl)
    assert lora_impl(wrapper) == "peft-fp32" and is_peft_class(layer)

    class SubLinear(nn.Linear):
        pass

    peft = import_peft()
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["0"], init_lora_weights=False)
    sub = peft.get_peft_model(nn.Sequential(SubLinear(16, 24)), cfg)
    assert type(lora_layers(sub)[0]) is peft.tuners.lora.Linear
    with pytest.raises(AdapterError, match="over a plain nn.Linear"):
        set_lora_impl(sub, impl)

    class SubLora(peft.tuners.lora.Linear):
        pass

    plain, plain_layer = biased_wrapper()
    plain_layer.__class__ = SubLora
    with pytest.raises(AdapterError, match="over a plain nn.Linear"):
        set_lora_impl(plain, impl)


@pytest.mark.parametrize(
    ("previous", "marker"), [("fused-bf16", "_dllm_lora_sb"), ("peft-bf16", ORIGINALS)]
)
def test_refused_switch_keeps_previous_impl(previous, marker):
    wrapper, bare = with_lora()
    block = blocks(2, seed=4)
    set_lora_impl(wrapper, previous)
    want = denoise(bare, block)
    layers = lora_layers(bare)
    classes = [type(layer) for layer in layers]
    wrapper.add_adapter("second", wrapper.peft_config["default"])
    for impl in ("merged-bf16", "peft-bf16", "peft-bf16-emulated"):
        with pytest.raises(AdapterError, match="exactly one active adapter"):
            set_lora_impl(wrapper, impl)
        assert lora_impl(bare) == previous
        assert [type(layer) for layer in layers] == classes
        assert all(marker in vars(layer) for layer in layers)
        assert torch.equal(denoise(bare, block), want)


def test_derive_failure_midway_rolls_back_to_peft(monkeypatch):
    from dllm_planners.models import nemotron_lora

    wrapper, bare = with_lora()
    block = blocks(2, seed=4)
    want = denoise(bare, block)
    layers = lora_layers(bare)
    real = nemotron_lora._derive
    calls = []

    def failing(layer, name, impl):
        calls.append(layer)
        if len(calls) == 3:
            raise RuntimeError("out of memory (simulated)")
        return real(layer, name, impl)

    set_lora_impl(wrapper, "fused-bf16")  # a previous impl: the rollback goes to PEFT, not to it
    monkeypatch.setattr(nemotron_lora, "_derive", failing)
    with pytest.raises(RuntimeError, match="simulated"):
        set_lora_impl(wrapper, "merged-bf16")
    assert len(calls) == 3
    assert lora_impl(bare) == "peft-fp32" and "_dllm_lora_impl" not in vars(bare)
    for layer in layers:
        assert is_peft_class(layer) and not any(k in vars(layer) for k in IMPL_STATE)
    assert torch.equal(denoise(bare, block), want)
    monkeypatch.setattr(nemotron_lora, "_derive", real)
    set_lora_impl(wrapper, "merged-bf16")  # and the switch works afterwards
    assert lora_impl(bare) == "merged-bf16"


@pytest.mark.parametrize("impl", LORA_IMPLS)
def test_no_reference_cycle_keeps_model_alive(impl):
    """With the cyclic collector off, deleting the model frees its LoRA layers and base weights
    under every impl (the old per-layer forward closures kept them until a gc pass)."""
    gc.collect()
    gc.disable()
    try:
        wrapper, bare = with_lora()
        set_lora_impl(wrapper, impl)
        layer = lora_layers(bare)[0]
        refs = [weakref.ref(layer), weakref.ref(layer.get_base_layer().weight)]
        del wrapper, bare, layer
        assert [ref() is None for ref in refs] == [True, True], impl
    finally:
        gc.enable()


@pytest.mark.parametrize("impl", VARIANTS)
def test_deepcopy_follows_its_own_state(impl):
    wrapper, bare = with_lora()
    set_lora_impl(wrapper, impl)
    clone = copy.deepcopy(wrapper)
    clone_bare = clone.get_base_model()
    assert lora_impl(clone_bare) == impl
    pairs = list(zip(lora_layers(bare), lora_layers(clone_bare), strict=True))
    x = torch.randn(2, 5, pairs[0][0].get_base_layer().in_features)
    with torch.no_grad():
        for orig, dup in pairs:
            assert dup is not orig and type(dup) is type(orig)
            assert all(
                getattr(dup, k).data_ptr() != getattr(orig, k).data_ptr()
                for k in DERIVED
                if k in vars(orig) and torch.is_tensor(vars(orig)[k])
            )
            orig._disable_adapters, dup._disable_adapters = False, True
        orig, dup = pairs[0]
        assert torch.equal(dup(x), dup.get_base_layer()(x))  # the copy is disabled, as its flag
        assert not torch.equal(orig(x), orig.get_base_layer()(x))  # the original is still enabled
        orig._disable_adapters, dup._disable_adapters = True, False
        assert torch.equal(orig(x), orig.get_base_layer()(x))
        assert not torch.equal(dup(x), dup.get_base_layer()(x))
    set_lora_impl(clone, "peft-fp32")  # the copy switches back on its own
    assert lora_impl(bare) == impl and all(is_peft_class(d) for _, d in pairs)
    if impl == "peft-bf16":  # PEFT's class throughout; the state is what differs
        assert all(ORIGINALS in vars(o) and ORIGINALS not in vars(d) for o, d in pairs)
    else:
        assert all(type(o) is not type(d) for o, d in pairs)


def adapter_params(layer):
    return [m.weight for m in (*layer.lora_A.values(), *layer.lora_B.values())]


def bf16_adapter_reference(wrapper):
    """PEFT's own forward with a bf16 adapter, built the way the plan names it: a deep copy of the
    model whose lora_A / lora_B modules are cast to bf16 (nothing of ours involved)."""
    ref = copy.deepcopy(wrapper)
    for layer in lora_layers(ref):
        for module in (*layer.lora_A.values(), *layer.lora_B.values()):
            module.bfloat16()
    return ref


@pytest.mark.parametrize("alpha", ALPHAS)
def test_peft_bf16_is_pefts_forward_with_a_bf16_adapter(alpha):
    wrapper, bare = with_lora(alpha)
    to_bf16_with_fp32_adapter(wrapper)
    block = blocks(3, seed=2)
    want_fp32 = denoise(bare, block)
    ref_bare = bf16_adapter_reference(wrapper).get_base_model()
    layers = lora_layers(bare)
    params = [p for layer in layers for p in adapter_params(layer)]
    assert all(p.dtype == torch.float32 for p in params)
    before = [p.detach().clone() for p in params]
    state = {k: v.clone() for k, v in wrapper.state_dict().items()}

    set_lora_impl(wrapper, "peft-bf16")
    assert lora_impl(bare) == "peft-bf16"
    assert all(is_peft_class(layer) for layer in layers)  # PEFT's class and forward, no override
    assert not any(k in vars(layer) for layer in layers for k in DERIVED)
    now = [p for layer in layers for p in adapter_params(layer)]
    assert all(a is b for a, b in zip(now, params, strict=True))  # the same Parameter objects
    assert all(p.dtype == torch.bfloat16 for p in now)  # the base dtype, in place
    assert {k: v.dtype for k, v in wrapper.state_dict().items() if "lora_" in k} == {
        k: torch.bfloat16 for k in state if "lora_" in k
    }
    assert wrapper.state_dict().keys() == state.keys()  # the originals are not state

    # Outputs equal PEFT's forward over the bf16 adapter weights, bit for bit
    got = denoise(bare, block)
    assert torch.equal(got, denoise(ref_bare, block))
    assert not torch.equal(got, want_fp32)  # a bf16 adapter is not the fp32 one

    set_lora_impl(wrapper, "peft-fp32")  # bit-exact fp32 back
    assert "_dllm_lora_impl" not in vars(bare)
    assert not any(k in vars(layer) for layer in layers for k in IMPL_STATE)
    after = [p for layer in layers for p in adapter_params(layer)]
    assert all(a is b for a, b in zip(after, params, strict=True))
    assert all(
        a.dtype == torch.float32 and torch.equal(a, b) for a, b in zip(after, before, strict=True)
    )
    restored = wrapper.state_dict()
    assert restored.keys() == state.keys()
    assert all(
        torch.equal(restored[k], state[k]) and restored[k].dtype == state[k].dtype for k in state
    )
    assert torch.equal(denoise(bare, block), want_fp32)


@pytest.mark.parametrize("alpha", ALPHAS)
def test_other_impls_after_peft_bf16_derive_from_the_fp32_originals(alpha):
    """Production dtypes (base bf16, adapter fp32): `merged-bf16` merges in fp32, so a derivation
    from the bf16-cast adapter would differ; after `peft-bf16` it must equal the one from a fresh
    `peft-fp32`, tensor for tensor and in the logits."""
    wrapper, bare = with_lora(alpha)
    to_bf16_with_fp32_adapter(wrapper)
    layers = lora_layers(bare)
    block = blocks(2, seed=4)
    for impl in ("peft-bf16-emulated", "fused-bf16", "merged-bf16", "peft-bf16"):
        set_lora_impl(wrapper, "peft-fp32")
        set_lora_impl(wrapper, impl)
        fresh_logits = denoise(bare, block)
        fresh = [
            {k: v.clone() for k, v in vars(layer).items() if k in DERIVED and torch.is_tensor(v)}
            for layer in layers
        ]
        set_lora_impl(wrapper, "peft-bf16")
        set_lora_impl(wrapper, impl)  # directly from peft-bf16
        assert lora_impl(bare) == impl
        assert torch.equal(denoise(bare, block), fresh_logits), (impl, alpha)
        now = [
            {k: v for k, v in vars(layer).items() if k in DERIVED and torch.is_tensor(v)}
            for layer in layers
        ]
        for want, got in zip(fresh, now, strict=True):
            assert want.keys() == got.keys()
            assert all(torch.equal(want[k], got[k]) for k in want)
        assert all((ORIGINALS in vars(layer)) == (impl == "peft-bf16") for layer in layers)
        assert all(p.dtype == torch.float32 for layer in layers for p in adapter_params(layer)) == (
            impl != "peft-bf16"
        )


def test_peft_bf16_derive_failure_midway_rolls_back_bit_exactly(monkeypatch):
    from dllm_planners.models import nemotron_lora

    wrapper, bare = with_lora()
    to_bf16_with_fp32_adapter(wrapper)
    block = blocks(2, seed=4)
    want = denoise(bare, block)
    layers = lora_layers(bare)
    params = [p for layer in layers for p in adapter_params(layer)]
    before = [p.detach().clone() for p in params]
    real = nemotron_lora._derive
    calls = []

    def failing(layer, name, impl):
        calls.append(layer)
        if len(calls) == 3:
            raise RuntimeError("out of memory (simulated)")
        return real(layer, name, impl)

    monkeypatch.setattr(nemotron_lora, "_derive", failing)
    with pytest.raises(RuntimeError, match="simulated"):
        set_lora_impl(wrapper, "peft-bf16")
    assert len(calls) == 3  # two layers were already cast when it failed
    assert lora_impl(bare) == "peft-fp32"
    assert not any(k in vars(layer) for layer in layers for k in IMPL_STATE)
    after = [p for layer in layers for p in adapter_params(layer)]
    assert all(a is b for a, b in zip(after, params, strict=True))
    assert all(
        a.dtype == torch.float32 and torch.equal(a, b) for a, b in zip(after, before, strict=True)
    )
    assert torch.equal(denoise(bare, block), want)
    monkeypatch.setattr(nemotron_lora, "_derive", real)
    set_lora_impl(wrapper, "peft-bf16")  # and the switch works afterwards
    assert lora_impl(bare) == "peft-bf16"


def test_peft_bf16_emulated_is_our_forward_of_the_same_ops():
    wrapper, bare = with_lora(20)
    to_bf16_with_fp32_adapter(wrapper)
    layers = lora_layers(bare)
    block = blocks(3, seed=2)
    set_lora_impl(wrapper, "peft-bf16")
    want = denoise(bare, block)
    set_lora_impl(wrapper, "peft-bf16-emulated")
    assert lora_impl(bare) == "peft-bf16-emulated"
    assert not any(is_peft_class(layer) for layer in layers)  # our subclass and forward
    assert all(isinstance(layer, import_peft().tuners.lora.Linear) for layer in layers)
    assert all(p.dtype == torch.float32 for layer in layers for p in adapter_params(layer))
    assert all(vars(layer)["_dllm_lora_a"].dtype == torch.bfloat16 for layer in layers)
    assert ORIGINALS not in vars(layers[0])
    assert torch.equal(denoise(bare, block), want)  # PEFT's op sequence, bit for bit


def test_peft_bf16_deepcopy_keeps_its_own_originals():
    wrapper, bare = with_lora()
    to_bf16_with_fp32_adapter(wrapper)
    set_lora_impl(wrapper, "peft-bf16")
    clone = copy.deepcopy(wrapper)
    clone_bare = clone.get_base_model()
    assert lora_impl(clone_bare) == "peft-bf16"
    set_lora_impl(clone, "peft-fp32")  # the copy goes back to fp32 on its own
    assert all(
        p.dtype == torch.float32 for layer in lora_layers(clone_bare) for p in adapter_params(layer)
    )
    assert all(
        p.dtype == torch.bfloat16 for layer in lora_layers(bare) for p in adapter_params(layer)
    )
    assert all(ORIGINALS in vars(layer) for layer in lora_layers(bare))
    set_lora_impl(wrapper, "peft-fp32")
    for orig, dup in zip(lora_layers(bare), lora_layers(clone_bare), strict=True):
        assert all(
            torch.equal(a, b)
            for a, b in zip(adapter_params(orig), adapter_params(dup), strict=True)
        )
