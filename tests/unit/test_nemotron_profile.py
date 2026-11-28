from types import SimpleNamespace

from dllm_planners.decoding.windows import PromptAlignedBlocks
from dllm_planners.models.nemotron import load_nemotron_adapter
from dllm_planners.runs.profiles import NEMOTRON_PROFILE, PROFILES


def test_profile_registered_for_the_dllm_key():
    assert PROFILES["nemotron-labs-diffusion-3b"] is NEMOTRON_PROFILE
    assert NEMOTRON_PROFILE.loader is load_nemotron_adapter
    assert NEMOTRON_PROFILE.make_windows() == PromptAlignedBlocks(32)
    assert not NEMOTRON_PROFILE.autoregressive and not NEMOTRON_PROFILE.supports_steps


def test_new_tokens_must_be_whole_blocks():
    check = NEMOTRON_PROFILE.check_new_tokens
    assert check(64) is None and check(512) is None
    assert check(48) is not None  # PromptAlignedBlocks would silently drop the remainder
    assert check(16) is not None
    assert check(0) is not None


def test_batch_loader_is_set_but_the_batched_engine_is_refused_until_the_bench_dispatches_it():
    from dllm_planners.models.nemotron_batch import load_nemotron_batch
    from dllm_planners.runs.config import RunConfig, validate_config

    assert NEMOTRON_PROFILE.batch_loader is load_nemotron_batch
    key = "nemotron-labs-diffusion-3b"
    assert validate_config(RunConfig(model=key, max_new_tokens=64)) == []
    pard = RunConfig(model=key, max_new_tokens=64, planner="threshold-prefix", tau=0.9)
    assert validate_config(pard) == []
    batched = RunConfig(model=key, max_new_tokens=64, engine="batched", batch_size=4)
    assert "not wired" in validate_config(batched)[0]
    words = RunConfig(model=key, max_new_tokens=64, planner="topk", k=2, grouping="one-per-word")
    assert "piece table" in validate_config(words)[0]


def test_loader_gets_max_new_tokens_from_the_run_config():
    cfg = SimpleNamespace(model="nemotron-labs-diffusion-3b", max_new_tokens=512)
    assert NEMOTRON_PROFILE.loader_kwargs(cfg) == {"max_new_tokens": 512}
