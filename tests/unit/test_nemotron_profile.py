from types import SimpleNamespace

import pytest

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


def test_batch_loader_is_set_and_the_batched_engine_is_accepted():
    """The bench dispatches batched cells to the profile's `batch_decode` (plan Task 5)."""
    from dllm_planners.models.nemotron_batch import load_nemotron_batch
    from dllm_planners.runs.config import RunConfig, validate_config

    assert NEMOTRON_PROFILE.batch_loader is load_nemotron_batch
    assert NEMOTRON_PROFILE.batch_decode is not None
    assert NEMOTRON_PROFILE.batch_loader_kwargs(None) == {}
    key = "nemotron-labs-diffusion-3b"
    assert validate_config(RunConfig(model=key, max_new_tokens=64)) == []
    pard = RunConfig(model=key, max_new_tokens=64, planner="threshold-prefix", tau=0.9)
    assert validate_config(pard) == []
    batched = RunConfig(model=key, max_new_tokens=64, engine="batched", batch_size=4)
    assert validate_config(batched) == []
    words = RunConfig(model=key, max_new_tokens=64, planner="topk", k=2, grouping="one-per-word")
    assert "piece table" in validate_config(words)[0]


@pytest.mark.parametrize(
    "grouping", ["one-per-word", "shifted-boundary", "no-adjacent-pair", "random-paced"]
)
def test_ar_key_refuses_every_grouping_arm(grouping):
    """The AR profile has a batch loader too, so the generic grouping check passes for it; its
    own validate must refuse (the HF AR keys are refused by the generic check)."""
    from dllm_planners.runs.config import RunConfig, validate_config

    for key in ("nemotron-labs-diffusion-3b-ar", "qwen3-0.6b-ar"):
        cfg = RunConfig(model=key, planner="topk", k=1, grouping=grouping)
        assert validate_config(cfg), key
    ok = RunConfig(model="nemotron-labs-diffusion-3b-ar", planner="topk", k=1)
    assert validate_config(ok) == []


def test_loader_gets_max_new_tokens_from_the_run_config():
    cfg = SimpleNamespace(model="nemotron-labs-diffusion-3b", max_new_tokens=512)
    assert NEMOTRON_PROFILE.loader_kwargs(cfg) == {"max_new_tokens": 512}
