"""A minimal decode StepRow as an older trace writes it (no requested / shortfall)."""

from dllm_planners.trace.manifest import SCHEMA_VERSION


def old_step_row(**extra):
    row = {
        "schema_version": SCHEMA_VERSION,
        "fwd": 0,
        "role": "decode",
        "block": 0,
        "win": [0, 4],
        "n_masked_total": 4,
        "n_masked_win": 4,
        "cand": [0],
        "conf": [0.5],
        "entropy": [0.1],
        "top_ids": [[1]],
        "top_p": [[0.5]],
        "chosen": [0],
        "tok": [1],
        "why": ["topk"],
        "chosen_conf": [0.5],
        "chosen_rank": [0],
        "group": 0,
        "units": [[0]],
        "cost": {"q_tokens": 1},
    }
    return {**row, **extra}
