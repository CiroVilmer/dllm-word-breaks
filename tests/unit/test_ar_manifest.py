"""The run manifest of an AR run (tiny model, no weights)."""

from dataclasses import replace

from dllm_planners.models.ar import ARAdapter, harness_generation_config
from dllm_planners.models.registry import get_entry, load_registry
from dllm_planners.runs import (
    PROFILES,
    RunConfig,
    build_planner_for,
    make_manifest,
    resolve_defaults,
)
from dllm_planners.trace.schema import Manifest
from tests.support.tiny_ar import prompt_ids, tiny_ar_model

KEY = "qwen2.5-7b-instruct-ar"
PAIR = "dream-7b-instruct"


class SpyTokenizer:
    def __init__(self):
        self.calls = 0

    def convert_ids_to_tokens(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("an AR manifest must not look the sentinel up")


def build(cfg=None):
    cfg = cfg or RunConfig(model=KEY, pairs_with=PAIR, max_new_tokens=32, chat=True)
    entry = get_entry(cfg.model)
    adapter = ARAdapter(tiny_ar_model("qwen2"), name=cfg.pairs_with, stop_ids=(93, 94), pad_id=0)
    tok = SpyTokenizer()
    manifest = make_manifest(
        cfg, PROFILES[cfg.model], entry, adapter, tok, build_planner_for(cfg), prompt_ids()
    )
    return manifest, adapter, tok


def test_ar_manifest_effective_decoding():
    manifest, adapter, _ = build()
    regime = manifest["regime"]
    assert regime["decoding"] == adapter.decoding_record(32)
    assert regime["decoding"]["do_sample"] is False
    assert regime["decoding"]["repetition_penalty"] == 1.0
    assert regime["decoding"]["eos_token_id"] == [93, 94]
    assert regime["max_new_tokens"] == 32
    assert regime["prompt_source"] == {
        "source": "dllm-ids",
        "dllm": PAIR,
        "dllm_revision": load_registry()[PAIR]["revision"],
    }
    assert regime["n_blocks"] == 31  # one slot per decode forward; the prefill forces token 0
    assert manifest["dtype"]["softmax_dtype"] == "float32"  # ARAdapter softmaxes in fp32
    assert regime["pairs_with"] == PAIR
    assert manifest["model"]["mask_token"] == ""
    assert manifest["model"]["paradigm"] == "autoregressive"
    assert manifest["model"]["key"] == KEY
    assert manifest["model"]["stop_ids"] == [93, 94]
    assert manifest["planner"]["count"]["params"]["k"] == 1


def test_ar_manifest_decoding_matches_the_helper():
    manifest, adapter, _ = build()
    cfg = harness_generation_config(adapter.spec.stop_ids, 0, 32)
    dec = manifest["regime"]["decoding"]
    assert dec["temperature"] is None and dec["top_p"] is None and dec["top_k"] is None
    assert dec["pad_token_id"] == cfg.pad_token_id and dec["num_beams"] == 1


def test_ar_mask_token_literal():
    _, _, tok = build()
    assert tok.calls == 0


def test_ar_manifest_validates_against_trace0():
    manifest, _, _ = build()
    Manifest.model_validate(manifest)


def test_ar_manifest_records_the_dllm_chat_kwargs():
    """Qwen3 pair: the prompt was rendered with the dLLM's kwargs (thinking off); say so."""
    cfg = resolve_defaults(RunConfig(model="qwen3-0.6b-ar", chat=True, max_new_tokens=32))
    manifest, _, _ = build(cfg)
    assert manifest["prompt"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert manifest["regime"]["prompt_source"]["dllm"] == "qwen3-0.6b-mdlm"


def test_own_template_prompt_source():
    cfg = RunConfig(
        model="llama-3-8b-instruct-ar", pairs_with="llada-8b-instruct", max_new_tokens=32, chat=True
    )
    manifest, _, _ = build(cfg)
    assert manifest["regime"]["prompt_source"] == {"source": "own-template"}
    assert manifest["regime"]["pairs_with"] == "llada-8b-instruct"
    assert manifest["prompt"]["chat_template_kwargs"] == {}


def test_dllm_regime_keys_unchanged():
    """A dLLM regime gets neither `decoding`, `prompt_source` nor `pairs_with`."""
    cfg = RunConfig(model="qwen3-0.6b-mdlm", steps=8, planner="topk")
    regime = PROFILES["qwen3-0.6b-mdlm"].regime(replace(cfg))
    assert not {"decoding", "prompt_source", "pairs_with"} & set(regime)
