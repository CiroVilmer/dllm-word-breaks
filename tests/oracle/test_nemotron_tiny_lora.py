"""A PEFT LoRA adapter on a tiny random-weight Nemotron built from the REAL remote code of the
pinned revision (CPU, fp32, no weights): the adapter runs only in bidirectional (diffusion)
forwards, never in the prefill, the commit or the AR mode (encoder + head path), on the B = 1
adapters and the batched decoder; force-off gives the base model's tokens; a save through the
PEFT wrapper reloads through `attach_adapter` with identical denoise logits.

LoRA r = 4 on the 7 linears of every encoder layer, `init_lora_weights=False` (B nonzero and
random, so an active adapter moves the logits). Skipped when the config and code files of the
pinned revision are not in the local HF cache. Random weights check the mechanics, not quality.
"""

from collections import Counter

import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import OneSlotWindow, PromptAlignedBlocks
from dllm_planners.models.nemotron import BLOCK, MASK_ID, STOP_ID, NemotronAdapter, diffusion_mode
from dllm_planners.models.nemotron_ar import NemotronARAdapter
from dllm_planners.models.nemotron_batch import decode_batch_nemotron
from dllm_planners.models.nemotron_lora import (
    ADAPTER_SCOPE,
    LORA_TARGETS,
    adapter_fingerprint,
    adapter_forced_off,
    adapter_info,
    attach_adapter,
    import_peft,
    lora_layers,
)
from tests.support.tiny_remote import tiny_remote_model

VOCAB = 512
MAX_NEW = 64
SHRINK = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": VOCAB,
}
N_LAYERS = SHRINK["num_hidden_layers"]


def tiny_base():
    """A fresh tiny model (same weights every call: tiny_remote_model seeds 0)."""
    model = tiny_remote_model("nemotron-labs-diffusion-3b", "AutoModel", SHRINK)
    with torch.no_grad():  # as test_nemotron_tiny_batch.py: spread confidences, never reveal mask
        model.diffusion_head.weight.mul_(40.0)
        model.diffusion_head.weight[MASK_ID].zero_()
    return model


def with_lora():
    """(PEFT wrapper, bare model) of a tiny model with a nonzero LoRA on the 7 targets."""
    peft = import_peft()
    torch.manual_seed(1)
    cfg = peft.LoraConfig(
        r=4,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=list(LORA_TARGETS),
        init_lora_weights=False,
    )
    wrapper = peft.get_peft_model(tiny_base(), cfg)
    wrapper.eval()
    return wrapper, wrapper.get_base_model()


class LoraSpy:
    """Counts lora_A calls and records whether layer 0 was in diffusion mode at each call; also
    records the mode of every attention call, so a test sees causal forwards did happen."""

    def __init__(self, model):
        self.model = model
        self.lora_modes: list[bool] = []
        self.attn_modes: list[bool] = []
        for layer in lora_layers(model):
            for module in layer.lora_A.values():
                module.register_forward_pre_hook(lambda *_: self.lora_modes.append(self.mode()))
        attn = model.encoder.layers[0].self_attn
        attn.register_forward_pre_hook(lambda *_: self.attn_modes.append(self.mode()))

    def mode(self) -> bool:
        return bool(self.model.encoder.layers[0].self_attn.diffusion_lm)

    @property
    def n(self) -> int:
        return len(self.lora_modes)


def rand_prompt(n, seed=0):
    gen = torch.Generator().manual_seed(seed * 1000 + n)
    return torch.randint(200, VOCAB, (n,), generator=gen).tolist()


def loop_diffusion(model, prompt):
    adapter = NemotronAdapter(model, max_new_tokens=MAX_NEW)
    stop = StopPolicy(stop_ids=(STOP_ID,), mask_id=MASK_ID)
    planner = build_planner("threshold-prefix", tau=0.9)
    return adapter, lambda: decode(
        adapter, planner, PromptAlignedBlocks(BLOCK), stop, torch.tensor(prompt), MAX_NEW
    )


def loop_ar(model, prompt):
    adapter = NemotronARAdapter(model, stop_ids=(STOP_ID,))
    stop = StopPolicy(stop_ids=(STOP_ID,), mask_id=adapter.spec.mask_id, early_exit=True)
    return decode(
        adapter, build_planner("top-k", k=1), OneSlotWindow(), stop, torch.tensor(prompt), MAX_NEW
    )


def test_lora_targets_are_the_seven_linears_of_every_layer():
    _, bare = with_lora()
    names = [n for n, m in bare.named_modules() if m in set(lora_layers(bare))]
    expected = {
        f"encoder.layers.{i}.{part}.{t}"
        for i in range(N_LAYERS)
        for part, targets in (("self_attn", LORA_TARGETS[:4]), ("mlp", LORA_TARGETS[4:]))
        for t in targets
    }
    assert len(names) == 7 * N_LAYERS and set(names) == expected


def test_lora_runs_only_in_bidirectional_forwards():
    """X3: lora_A runs in every denoise forward (all 7 x layers) and in no prefill, commit or AR
    forward; the B = 1 adapters by method, the batched decoder by the mode at call time."""
    wrapper, bare = with_lora()
    spy = LoraSpy(bare)
    prompt = rand_prompt(19)

    adapter, run = loop_diffusion(wrapper, prompt)  # the wrapper is accepted as the model
    per_method, calls = Counter(), Counter()
    for name in ("prefill", "forward_window", "after_window"):
        original = getattr(adapter, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            before = spy.n
            out = _original(*args, **kwargs)
            per_method[_name] += spy.n - before
            calls[_name] += 1
            return out

        setattr(adapter, name, counted)
    run()
    assert calls["prefill"] == 1 and calls["after_window"] >= 1 and calls["forward_window"] >= 2
    assert per_method["prefill"] == 0 and per_method["after_window"] == 0
    assert per_method["forward_window"] == 7 * N_LAYERS * calls["forward_window"]

    before = spy.n
    loop_ar(bare, prompt)  # encoder + diffusion_head path
    assert spy.n == before

    spy.lora_modes.clear(), spy.attn_modes.clear()
    prompts = [rand_prompt(n, seed=2) for n in (7, 40)]
    decode_batch_nemotron(
        bare, prompts, MAX_NEW, mode="diffusion", planner=build_planner("threshold-prefix", tau=0.9)
    )
    assert spy.n > 0 and all(spy.lora_modes)  # only in diffusion mode
    assert False in spy.attn_modes  # the causal prefill and commits did run, without lora
    spy.lora_modes.clear(), spy.attn_modes.clear()
    decode_batch_nemotron(bare, prompts, MAX_NEW, mode="ar")
    assert spy.n == 0 and spy.attn_modes and not any(spy.attn_modes)


def test_forced_off_gives_zero_lora_calls_and_base_tokens():
    wrapper, bare = with_lora()
    base = tiny_base()
    spy = LoraSpy(bare)
    prompt = rand_prompt(23, seed=5)
    block = torch.tensor([[prompt[-1]] + [MASK_ID] * (BLOCK - 1)])
    with torch.no_grad(), diffusion_mode(bare, on=True):
        lora_logits = bare(block, use_cache=False).logits
    with torch.no_grad(), diffusion_mode(base, on=True):
        base_logits = base(block, use_cache=False).logits
    assert not torch.allclose(lora_logits, base_logits)  # the adapter is live in diffusion
    spy.lora_modes.clear()

    with adapter_forced_off(wrapper):
        ours = loop_diffusion(bare, prompt)[1]()
        batched = decode_batch_nemotron(
            bare, [prompt], MAX_NEW, mode="diffusion", planner=build_planner("top-k", k=2)
        )
    assert spy.n == 0
    assert ours.output_ids == loop_diffusion(base, prompt)[1]().output_ids
    ref = decode_batch_nemotron(
        base, [prompt], MAX_NEW, mode="diffusion", planner=build_planner("top-k", k=2)
    )
    assert batched.rows[0].output_ids == ref.rows[0].output_ids
    assert all(not layer._disable_adapters for layer in lora_layers(bare))  # restored


def test_nonzero_lora_leaves_ar_mode_unchanged():
    _, bare = with_lora()
    base = tiny_base()
    prompt = rand_prompt(17, seed=4)
    ids = torch.tensor([prompt])
    with torch.no_grad():
        with diffusion_mode(bare, on=False):
            ours = bare(ids, use_cache=True, use_causal_mask=True).logits
        with diffusion_mode(base, on=False):
            ref = base(ids, use_cache=True, use_causal_mask=True).logits
    assert torch.equal(ours, ref)
    assert loop_ar(bare, prompt).output_ids == loop_ar(base, prompt).output_ids
    prompts = [rand_prompt(n, seed=6) for n in (9, 30)]
    a = decode_batch_nemotron(bare, prompts, MAX_NEW, mode="ar")
    b = decode_batch_nemotron(base, prompts, MAX_NEW, mode="ar")
    assert [r.output_ids for r in a.rows] == [r.output_ids for r in b.rows]


def test_save_reload_roundtrip_through_peft_wrapper(tmp_path):
    wrapper, bare = with_lora()
    # the tiny vocab differs from the hub config's, so PEFT would also save the embeddings
    wrapper.save_pretrained(str(tmp_path / "ckpt"), save_embedding_layers=False)
    (tmp_path / "ckpt" / "step.json").write_text('{"step": 3}', "utf-8")
    entry = {
        "path": "ckpt",
        "fingerprint": adapter_fingerprint(tmp_path / "ckpt"),
        "scope": ADAPTER_SCOPE,
    }
    reloaded = attach_adapter(tiny_base(), entry, root=tmp_path, require_step=True)
    assert adapter_info(reloaded)["step"] == {"step": 3}
    assert len(lora_layers(reloaded)) == 7 * N_LAYERS
    block = torch.tensor([[rand_prompt(5)[-1]] + [MASK_ID] * (BLOCK - 1)])
    with torch.no_grad():
        with diffusion_mode(bare, on=True):
            want = bare(block, use_cache=False).logits
        with diffusion_mode(reloaded, on=True):
            got = reloaded(block, use_cache=False).logits
    assert torch.equal(got, want)
