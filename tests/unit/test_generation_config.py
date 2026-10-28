from dllm_planners.models.ar import harness_generation_config


def test_generation_config_explicit():
    cfg = harness_generation_config((151645, 151643), 151643, 64)
    assert cfg.do_sample is False
    assert cfg.num_beams == 1
    assert cfg.temperature is None
    assert cfg.top_p is None
    assert cfg.top_k is None
    assert cfg.repetition_penalty == 1.0
    assert cfg.eos_token_id == [151645, 151643]
    assert cfg.pad_token_id == 151643
    assert cfg.max_new_tokens == 64


def test_ar_adapter_spec_and_decoding_record():
    from dllm_planners.models.ar import ARAdapter
    from tests.support.tiny_ar import VOCAB, tiny_ar_model

    adapter = ARAdapter(tiny_ar_model("qwen2"), name="tiny", stop_ids=(7, 8), pad_id=0)
    spec = adapter.spec
    assert (spec.mask_id, spec.stop_ids, spec.native_block, spec.logit_shift) == (
        VOCAB,
        (7, 8),
        None,
        True,
    )
    record = adapter.decoding_record(32)
    assert record["eos_token_id"] == [7, 8] and record["max_new_tokens"] == 32
    assert record["do_sample"] is False and record["repetition_penalty"] == 1.0
    assert record["attn_implementation"] == "sdpa"
