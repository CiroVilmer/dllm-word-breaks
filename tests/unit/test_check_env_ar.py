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


def test_snapshot_status_tells_weights_from_tokenizer_only(tmp_path, monkeypatch):
    module = load_script()
    entry = {"hf_id": "x/y", "revision": "r"}
    monkeypatch.setattr(module, "snapshot_download", lambda *a, **k: str(tmp_path))
    (tmp_path / "tokenizer.json").write_text("{}")
    assert module.snapshot_status(entry)[0] == "no weights"
    assert not module.is_downloaded(entry)
    (tmp_path / "model.safetensors").write_bytes(b"0" * 10)
    assert module.snapshot_status(entry)[0] == "present"

    def missing(*_a, **_k):
        raise OSError("not cached")

    monkeypatch.setattr(module, "snapshot_download", missing)
    assert module.snapshot_status(entry) == ("MISSING", 0.0)
