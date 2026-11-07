"""CPU wall clock of `analysis.contrasts.bootstrap_contrast` on synthetic data the size of the
comparison experiment (no model, no GPU, no files written).

Usage:
    uv run python scripts/time_contrasts.py [--n-resamples 10000] [--repeats 3]

Data (seeded with `numpy.random.default_rng(0)`): FLORES-like, 1012 sentences x 24 chrF++
statistics per cell (`integers(5, 60)`, match <= min(hyp, ref)); MGSM-like, 250 items of 0/1
scores (p = 0.6), plus a 2-seed Dream-like cell for `seeds="resample"`. Prints the best of
`--repeats` runs per case, in seconds.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from dllm_planners.analysis import contrasts as C

CELLS = [("dllm", "es"), ("ar", "es"), ("dllm", "en"), ("ar", "en")]


def _chrf_rows(rng: np.random.Generator, n: int) -> list[dict]:
    rows = []
    for cell in CELLS:
        s = rng.integers(5, 60, size=(n, 24)).astype(float)
        s[:, 2::3] = np.minimum(s[:, 2::3], np.minimum(s[:, 0::3], s[:, 1::3]))
        rows += [{"item": f"s{i:04d}", "cell": cell, "stats": tuple(v)} for i, v in enumerate(s)]
    return rows


def _binary_rows(rng: np.random.Generator, n: int) -> list[dict]:
    rows = [
        {"item": f"m{i:03d}", "cell": c, "value": float(rng.random() < 0.6)}
        for c in CELLS
        for i in range(n)
    ]
    rows += [
        {
            "item": f"m{i:03d}",
            "cell": ("dream", "es"),
            "value": float(rng.random() < 0.6),
            "seed": s,
        }
        for i in range(n)
        for s in (0, 1)
    ]
    return rows


def _best(rows, w, m, kw, b: int, repeats: int) -> float:
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        C.bootstrap_contrast(rows, w, m, n_resamples=b, **kw)
        times.append(time.perf_counter() - t)
    return min(times)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-resamples", type=int, default=C.N_RESAMPLES)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    flores, mgsm = _chrf_rows(rng, 1012), _binary_rows(rng, 250)
    b = args.n_resamples
    cases = {
        "FLORES 1012, chrF++, 2 cells": (flores, C.difference(*CELLS[:2]), C.chrf_metric(), {}),
        "FLORES 1012, chrF++, 4-cell interaction": (
            flores,
            C.interaction(*CELLS),
            C.chrf_metric(),
            {},
        ),
        "MGSM 250, mean, 2 cells": (mgsm, C.difference(*CELLS[:2]), C.mean_metric(), {}),
        "MGSM 250, mean, 4-cell interaction": (mgsm, C.interaction(*CELLS), C.mean_metric(), {}),
        "MGSM 250, 2 seeds resampled": (
            mgsm,
            C.difference(("dream", "es"), CELLS[1]),
            C.mean_metric(),
            {"seeds": "resample"},
        ),
    }
    print(f"numpy {np.__version__}, {b} resamples, best of {args.repeats}")
    for name, (rows, w, m, kw) in cases.items():
        secs = _best(rows, w, m, kw, b, args.repeats)
        print(f"{name}: {secs:.2f} s")


if __name__ == "__main__":
    main()
