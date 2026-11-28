import pytest

from dllm_planners.models.nemotron import (
    BLOCK,
    BOS_ID,
    MASK_ID,
    PAD_ID,
    STOP_ID,
    diffusion_mode,
)
from tests.support.stub_nemotron import StubNemotronModel


def flags(m):
    return [layer.self_attn.diffusion_lm for layer in m.encoder.layers]


def test_constants():
    assert (BLOCK, MASK_ID, STOP_ID, BOS_ID, PAD_ID) == (32, 100, 11, 1, 0)


def test_diffusion_mode_restores_on_exception():
    m = StubNemotronModel(n_layers=3, diffusion_lm=True)
    with pytest.raises(RuntimeError):
        with diffusion_mode(m, on=False):
            assert all(not layer.self_attn.diffusion_lm for layer in m.encoder.layers)
            raise RuntimeError
    assert all(layer.self_attn.diffusion_lm for layer in m.encoder.layers)


def test_diffusion_mode_on_sets_and_restores():
    m = StubNemotronModel(n_layers=3, diffusion_lm=False)
    with diffusion_mode(m, on=True):
        assert flags(m) == [True] * 3
    assert flags(m) == [False] * 3


def test_restores_each_layers_previous_value():
    m = StubNemotronModel(n_layers=3, diffusion_lm=True)
    m.encoder.layers[1].self_attn.diffusion_lm = False
    with diffusion_mode(m, on=True):
        assert flags(m) == [True] * 3
    assert flags(m) == [True, False, True]


def test_layers_without_the_flag_are_skipped():
    m = StubNemotronModel(n_layers=2)
    del m.encoder.layers[0].self_attn.diffusion_lm
    with diffusion_mode(m, on=False):
        assert not hasattr(m.encoder.layers[0].self_attn, "diffusion_lm")
        assert m.encoder.layers[1].self_attn.diffusion_lm is False
    assert not hasattr(m.encoder.layers[0].self_attn, "diffusion_lm")
    assert m.encoder.layers[1].self_attn.diffusion_lm is True
