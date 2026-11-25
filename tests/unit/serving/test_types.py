from dllm_planners.runs.config import ENGINE_BATCHED, ENGINE_LOOP
from dllm_planners.serving.types import DecodeSettings, new_request_id, validate_settings

V2 = "fast-dllm-v2-1.5b"


def test_batch_key_ignores_seed():
    a = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64, seed=1)
    b = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64, seed=2)
    assert a.batch_key() == b.batch_key()


def test_batch_key_differs_on_tau():
    a = DecodeSettings("threshold-prefix", tau=0.9)
    b = DecodeSettings("threshold-prefix", tau=0.7)
    assert a.batch_key() != b.batch_key()


def test_threshold_prefix_without_tau_is_invalid():
    assert validate_settings(V2, DecodeSettings("threshold-prefix", max_new_tokens=64))


def test_topk_without_k_is_invalid():
    assert validate_settings(V2, DecodeSettings("topk", max_new_tokens=64))


def test_v2_max_new_tokens_not_multiple_of_32_is_invalid():
    s = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=50)
    assert validate_settings(V2, s)


def test_valid_settings_have_no_problems():
    s = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64)
    assert validate_settings(V2, s) == []


def test_v2_run_config_is_batched():
    s = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64)
    cfg = s.to_run_config(V2, batch_size=4)
    assert (cfg.engine, cfg.batch_size, cfg.chat) == (ENGINE_BATCHED, 4, True)


def test_other_model_run_config_is_loop():
    cfg = DecodeSettings("topk", k=1, max_new_tokens=64).to_run_config(
        "qwen3-0.6b-mdlm", batch_size=4
    )
    assert (cfg.engine, cfg.batch_size) == (ENGINE_LOOP, 1)


def test_request_ids_are_distinct_and_short():
    a, b = new_request_id(), new_request_id()
    assert a != b and len(a) == 12
