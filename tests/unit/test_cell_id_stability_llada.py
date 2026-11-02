"""The `h001-pilot` LLaDA cell ids must not change when the spec gains keys (`eos_suppress`,
rate kind `topk`): an absent `eos_suppress` is the same cell as before. Pinned from `main` at
9a5a844 (`bench.py plan configs/experiments/h001-pilot.yaml`)."""

from pathlib import Path

from dllm_planners.bench.spec import expand, load_spec

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "configs" / "experiments" / "h001-pilot.yaml"
PILOT_LLADA = {
    "h001-pilot-llada-8b-instruct-steps256-s0": "4059e175958e",
    "h001-pilot-llada-8b-instruct-steps128-s0": "49fab1fc6d19",
    "h001-pilot-llada-8b-instruct-steps64-s0": "8eda0781c160",
}


def test_pilot_llada_cell_ids_unchanged():
    cells = [c for c in expand(load_spec(PILOT)) if c.model == "llada-8b-instruct"]
    assert {c.run_id: c.cell_id for c in cells} == PILOT_LLADA
    assert all(c.eos_suppress is None and not c.config.no_eos_suppress for c in cells)
