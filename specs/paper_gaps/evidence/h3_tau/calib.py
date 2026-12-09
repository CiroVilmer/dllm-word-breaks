# ruff: noqa
"""Calibrations of the counterfactual (scratch).

1. conf_scale: rebuild softmax(s * logits) top-1 from M1's tau 0.9 trace (top-5 probs; the tail
   bounded by R * p5^(s-1)), simulate PARD tau 0.9 on the scaled confs (stale / optimistic), compare
   with the actual cs1.15 / cs1.3 decodes (items.csv).
2. L2R divergence: per sample, simulate tau' on the L2R trace (every pointer is a visited state)
   and count committed tokens whose argmax differs from the L2R token; fraction of samples with
   zero such tokens; compare at tau' 0.9 with the actual PARD 0.9 vs L2R identical-output rate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import cf_tau as C  # noqa: E402


def bf16_list(xs):
    return torch.tensor(xs, dtype=torch.float32).to(torch.bfloat16).float().tolist()


def scale_states(samples, s):
    for smp in samples:
        for blk in smp["blocks"]:
            for st in blk["states"]:
                lo, hi = [], []
                for tp in st["top_p"]:
                    p1 = tp[0]
                    S5 = sum(x**s for x in tp)
                    R = max(0.0, 1.0 - sum(tp))
                    tail = R * (tp[-1] ** (s - 1))
                    hi.append(p1**s / S5 if S5 > 0 else 0.0)
                    lo.append(p1**s / (S5 + tail) if S5 + tail > 0 else 0.0)
                st[f"lo{s}"] = bf16_list(lo)
                st[f"hi{s}"] = bf16_list(hi)


def conf_scale_calib():
    rid = "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-s0"
    samples = C.load_run(C.REPO / "runs" / rid, keep_top=True)
    items = C.REPO / "results/ft-es-c1-mgsm-es/items.csv"
    thr = C.bf16(0.9)
    for s, cs_rid in (
        (1.15, "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-cs1.15-s0"),
        (1.3, "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-cs1.3-s0"),
    ):
        scale_states(samples, s)
        actual = C.items_tpf(cs_rid, items)
        act = sum(actual.values()) / len(actual)
        out = []
        for key in (f"lo{s}", f"hi{s}"):
            for mode in ("stale", "optimistic"):
                v = [C.sample_tpf(x, thr, mode, conf_key=key)[0] for x in samples]
                out.append(f"{key}/{mode}={sum(v) / len(v):.3f}")
        print(f"conf_scale {s}: actual tpf={act:.3f} (n={len(actual)}); est: " + " ".join(out))
        # which unscaled tau' gives the same estimated tpf (stale, unscaled conf)
    for tau in (0.8, 0.82, 0.84, 0.85, 0.86, 0.87, 0.88):
        v = [C.sample_tpf(x, C.bf16(tau), "stale")[0] for x in samples]
        o = [C.sample_tpf(x, C.bf16(tau), "optimistic")[0] for x in samples]
        print(f"  M1 unscaled tau'={tau}: stale={sum(v) / len(v):.3f} opt={sum(o) / len(o):.3f}")


def l2r_divergence():
    l2r = C.load_run(
        C.REPO / "runs/nemo-a-mgsm-nemotron-labs-diffusion-3b-ptau1.0-b32-s0", keep_top=True
    )
    pard_dir = C.REPO / "runs/nemo-a-mgsm-nemotron-labs-diffusion-3b-ptau0.9-b32-s0/samples"
    ident = 0
    n = 0
    for smp in l2r:
        a = json.loads(
            (
                C.REPO
                / "runs/nemo-a-mgsm-nemotron-labs-diffusion-3b-ptau1.0-b32-s0/samples"
                / smp["id"]
                / "result.json"
            ).read_text(encoding="utf-8")
        )
        b = json.loads((pard_dir / smp["id"] / "result.json").read_text(encoding="utf-8"))

        def content(r):
            ids = r["output_ids"]
            k = next((i for i, t in enumerate(ids) if t in C.STOP_IDS), len(ids))
            return ids[:k]

        n += 1
        ident += content(a) == content(b)
    print(f"actual: PARD 0.9 vs L2R identical content ids: {ident}/{n} = {ident / n:.3f}")
    for tau in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4):
        thr = C.bf16(tau)
        zero = 0
        tot_div = 0
        first_div_pos = []
        for smp in l2r:
            dv = [0, 0]
            C.sample_tpf(smp, thr, "stale", diverge=dv)
            zero += dv[0] == 0
            tot_div += dv[0]
        print(
            f"tau'={tau:.2f}: samples with no divergent commit {zero}/{len(l2r)} = {zero / len(l2r):.3f}; "
            f"mean divergent committed tokens per sample {tot_div / len(l2r):.2f}"
        )


if __name__ == "__main__":
    if sys.argv[1] == "cs":
        conf_scale_calib()
    else:
        l2r_divergence()
