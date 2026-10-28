import importlib.util
from pathlib import Path

import pytest
import torch

from dllm_planners.models.registry import load_registry

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_env.py"


def load_script():
    spec = importlib.util.spec_from_file_location("check_env_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_env_forward_ids_for_every_registry_entry():
    module = load_script()
    prompt = torch.tensor([[5, 6, 7]])
    for key, entry in load_registry().items():
        ids = module.forward_input_ids(entry, prompt)  # must not raise on null mask ids
        if entry["paradigm"] == "autoregressive":
            assert torch.equal(ids, prompt), key
        else:
            assert ids.shape == (1, 3 + module.NUM_MASKS), key
            assert int(ids[0, -1]) == entry["mask_token_id"], key


def test_check_env_rejects_unknown_maskless_entry():
    module = load_script()
    with pytest.raises(SystemExit, match="not autoregressive"):
        module.forward_input_ids({"mask_token_id": None}, torch.tensor([[1]]))
