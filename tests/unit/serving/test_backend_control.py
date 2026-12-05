"""HarnessBackend.load / release: the explicit load before a round and the release after it
(design 2026-12-04, models take turns on the GPU)."""

from dllm_planners.serving.backend import HarnessBackend
from dllm_planners.serving.types import DecodeSettings

V2 = "fast-dllm-v2-1.5b"


def counting_backend():
    calls = []

    def loader():
        calls.append("load")
        return object(), object()

    return HarnessBackend(V2, loader=loader), calls


def test_load_loads_once_and_reports_it():
    backend, calls = counting_backend()
    settings = DecodeSettings("threshold-prefix", tau=0.9)
    assert backend.loaded is False
    backend.load(settings)
    backend.load(settings)
    assert calls == ["load"] and backend.loaded is True


def test_release_drops_the_model_and_the_next_load_reloads():
    backend, calls = counting_backend()
    settings = DecodeSettings("threshold-prefix", tau=0.9)
    backend.load(settings)
    backend.release()
    assert backend.loaded is False
    backend.release()  # releasing twice is harmless
    backend.load(settings)
    assert calls == ["load", "load"]


def _cfg():
    return DecodeSettings("threshold-prefix", tau=0.9).to_run_config(V2, batch_size=1)


def test_a_held_release_refuses_to_reload_behind_the_persona_model():
    """Inspector finding 2026-12-05: while a persona run lends the GPU, a web chat must not
    reload the server's model next to the persona model (OOM). It fails instead."""
    import pytest

    backend, calls = counting_backend()
    backend.load(DecodeSettings("threshold-prefix", tau=0.9))
    backend.release()
    with pytest.raises(RuntimeError, match="swap-models"):
        backend._load(_cfg())
    backend.load(DecodeSettings("threshold-prefix", tau=0.9))  # an explicit load lifts the hold
    assert backend.held is False and calls == ["load", "load"]


def test_a_release_without_hold_lets_the_next_job_reload():
    backend, calls = counting_backend()
    backend.load(DecodeSettings("threshold-prefix", tau=0.9))
    backend.release(hold=False)
    backend._load(_cfg())
    assert calls == ["load", "load"] and backend.loaded is True
