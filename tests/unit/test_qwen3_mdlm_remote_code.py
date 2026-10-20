"""Config-only check (no weights) that the Qwen3-mdlm remote code resolves without `dllm`."""

import pytest

from dllm_planners.models import qwen3_mdlm
from dllm_planners.models.registry import get_entry

ENTRY = get_entry("qwen3-0.6b-mdlm")


def _load_config():
    import transformers

    return transformers.AutoConfig.from_pretrained(
        ENTRY["hf_id"],
        revision=ENTRY["revision"],
        trust_remote_code=ENTRY["trust_remote_code"],
        local_files_only=True,
    )


def test_config_resolves_despite_the_main_only_dllm_import():
    pytest.importorskip("transformers")
    try:
        with qwen3_mdlm.ignoring_remote_imports():
            config = _load_config()
    except OSError as err:
        pytest.skip(f"snapshot not in the local HF cache: {err}")
    assert type(config).__name__ == "A2DQwen3Config"


def test_get_imports_is_restored_after_the_context():
    dmu = pytest.importorskip("transformers.dynamic_module_utils")
    original = dmu.get_imports
    with qwen3_mdlm.ignoring_remote_imports():
        assert dmu.get_imports is not original
    assert dmu.get_imports is original


def test_get_imports_is_restored_when_the_body_raises():
    dmu = pytest.importorskip("transformers.dynamic_module_utils")
    original = dmu.get_imports
    with pytest.raises(RuntimeError), qwen3_mdlm.ignoring_remote_imports():
        raise RuntimeError("boom")
    assert dmu.get_imports is original
