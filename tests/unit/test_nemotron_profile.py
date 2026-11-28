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


def test_loader_gets_max_new_tokens_from_the_run_config():
    cfg = SimpleNamespace(model="nemotron-labs-diffusion-3b", max_new_tokens=512)
    assert NEMOTRON_PROFILE.loader_kwargs(cfg) == {"max_new_tokens": 512}
