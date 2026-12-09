# ruff: noqa
"""One-step counterfactual of PARD (threshold-prefix) tokens per forward at other tau values,
from recorded traces. Scratch analysis, no GPU, no model.

Rule (src/dllm_planners/decoding/planners/count.py ThresholdPrefix): leading run of candidates
(masked positions of the 32-slot block, ascending) with conf > tau (compared in bf16), else
1 (leftmost). tpf_content = n_content / nfe_to_last_content (analysis/items.py content_counts).

Estimators per block (pointer p = number of the block's candidates already revealed):
- stale:      use the latest visited state s with r_s <= p, confs from index p - r_s on
              (less context than the tau' trajectory would have).
- optimistic: as stale, but once the run reaches r_{s+1}, continue in state s+1's confs
              (more context than the tau' trajectory would have).
Both equal the recorded schedule at the recorded tau. Output tokens and n_content are held
fixed (the recorded ones).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
STOP_IDS = {11}
TAUS = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30 .. 0.95


def bf16(x: float) -> float:
    return torch.tensor(x, dtype=torch.bfloat16).item()


def load_sample(sdir: Path, keep_top: bool = False):
    res = json.loads((sdir / "result.json").read_text(encoding="utf-8"))
    toks = res["tokens"]
    k = next((i for i, t in enumerate(toks) if t["id"] in STOP_IDS), len(toks))
    content = toks[:k]
    n_content = len(content)
    if n_content == 0:
        return None
    last_fwd = max(int(t["reveal_fwd"]) for t in content)
    last_pos = max(int(t["pos"]) for t in content)
    final_tok = {int(t["pos"]): int(t["id"]) for t in toks}
    steps = []
    with open(sdir / "steps.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            steps.append(r)
    nfe_actual = sum(1 for r in steps if r["fwd"] <= last_fwd)
    blocks: dict[int, dict] = {}
    for r in steps:
        if r["role"] != "decode":
            continue
        b = int(r["block"])
        cand = r["cand"]
        blk = blocks.setdefault(b, {"states": [], "D_actual": 0})
        first = b + 1
        rr = cand[0] - first
        assert cand == list(range(cand[0], cand[0] + len(cand))), "cand not contiguous"
        assert rr >= 0
        st = {"r": rr, "conf": r["conf"], "n": len(r["chosen"]), "fwd": r["fwd"]}
        if keep_top:
            st["top_p"] = r["top_p"]
            st["top_id0"] = [t[0] for t in r["top_ids"]]
        st["cand0"] = cand[0]
        blk["states"].append(st)
        if r["fwd"] <= last_fwd:
            blk["D_actual"] += 1
    # target index per block
    for b, blk in blocks.items():
        last_in_block = b + 31
        T = min(last_in_block, last_pos) - (b + 1)
        blk["T"] = T  # -1 or less => no decode forward needed (but then D_actual must be 0)
        sts = blk["states"]
        for a, c in zip(sts, sts[1:]):
            assert c["r"] > a["r"], "pointer not increasing"
        if sts and sts[0]["r"] != 0 and T >= 0:
            raise AssertionError(f"{sdir}: first state of block {b} has r={sts[0]['r']}")
        blk["final_tok"] = final_tok
        blk["b"] = b
    return {
        "id": sdir.name,
        "n_content": n_content,
        "nfe_actual": nfe_actual,
        "blocks": [blocks[b] for b in sorted(blocks)],
    }


def run_len(conf, i, thr):
    n = 0
    while i + n < len(conf) and conf[i + n] > thr:
        n += 1
    return n


def sim_block(blk, thr, mode, conf_key="conf", diverge=None):
    """Decode forwards needed to reveal candidate indices 0..T at threshold thr."""
    T = blk["T"]
    if T < 0:
        return 0
    sts = blk["states"]
    p = 0
    fw = 0
    j = 0  # index of latest state with r <= p
    while p <= T:
        while j + 1 < len(sts) and sts[j + 1]["r"] <= p:
            j += 1
        s = sts[j]
        conf = s[conf_key]
        i = p - s["r"]
        n = run_len(conf, i, thr)
        reached = p + n
        if mode == "optimistic" and j + 1 < len(sts) and reached >= sts[j + 1]["r"] and p > s["r"]:
            # the run in s covers up to r_{j+1}; continue in the fresher state j+1
            nxt = sts[j + 1]
            # positions p..r_{j+1}-1 counted from s; continue at index 0 of nxt
            n2 = run_len(nxt[conf_key], 0, thr)
            reached = nxt["r"] + n2
            n = reached - p
        forced = n == 0
        if n == 0:
            n = 1
            reached = p + 1
        if diverge is not None and not forced:
            # count committed tokens whose argmax in the state used differs from final token
            for q in range(p, min(reached, T + 1)):
                # state used for position q: s (stale part); approximation
                idx = q - s["r"]
                if idx < len(s.get("top_id0", [])):
                    tp = s["top_p"][idx]
                    if len(tp) > 1 and tp[0] == tp[1]:
                        continue  # bf16 tie: argmax not identifiable from the trace
                    pos = s["cand0"] + idx
                    if s["top_id0"][idx] != blk["final_tok"].get(pos):
                        diverge[0] += 1
                    diverge[1] += 1
        p = reached
        fw += 1
    return fw


def sample_tpf(sample, thr, mode, conf_key="conf", diverge=None):
    nfe = sample["nfe_actual"]
    for blk in sample["blocks"]:
        nfe += sim_block(blk, thr, mode, conf_key, diverge) - blk["D_actual"]
    return sample["n_content"] / nfe, nfe


def load_run(run_dir: Path, lang="es", keep_top=False):
    out = []
    for sdir in sorted((run_dir / "samples").iterdir()):
        if not sdir.name.startswith(f"mgsm-{lang}-"):
            continue
        s = load_sample(sdir, keep_top)
        if s is not None:
            out.append(s)
    return out


def items_tpf(run_id: str, items_csv: Path):
    d = {}
    with open(items_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == run_id and row["tpf_content"]:
                d[row["item_id"]] = float(row["tpf_content"])
    return d


def main():
    which = sys.argv[1]
    runs = {
        "M0": "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ptau0.9-b32-s0",
        "M1": "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-s0",
        "M2": "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0",
        "M1cs1.15": "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-cs1.15-s0",
        "M1cs1.3": "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-cs1.3-s0",
        "nemoL2R": "nemo-a-mgsm-nemotron-labs-diffusion-3b-ptau1.0-b32-s0",
        "nemoPARD": "nemo-a-mgsm-nemotron-labs-diffusion-3b-ptau0.9-b32-s0",
    }
    run_id = runs[which]
    samples = load_run(REPO / "runs" / run_id, keep_top=True)
    items_csv = (
        REPO / "results/nemo-a-mgsm/items.csv"
        if which.startswith("nemo")
        else REPO / "results/ft-es-c1-mgsm-es/items.csv"
    )
    ref = items_tpf(run_id, items_csv)
    # check: recorded schedule reproduces items.csv tpf_content
    rec_tau = 1.0 if which == "nemoL2R" else 0.9
    thr_rec = bf16(rec_tau)
    bad = 0
    for s in samples:
        for mode in ("stale", "optimistic"):
            t, _ = sample_tpf(s, thr_rec, mode)
            if abs(t - ref[s["id"]]) > 1e-9:
                bad += 1
    mean_ref = sum(ref[s["id"]] for s in samples) / len(samples)
    print(
        f"{which}: n={len(samples)} items.csv mean tpf={mean_ref:.4f} mismatches at recorded tau={bad}"
    )
    rows = []
    for tau in TAUS:
        thr = bf16(tau)
        for mode in ("stale", "optimistic"):
            dv = [0, 0]
            vals = [sample_tpf(s, thr, mode, diverge=dv)[0] for s in samples]
            m = sum(vals) / len(vals)
            rows.append(
                {
                    "run": which,
                    "tau": tau,
                    "mode": mode,
                    "tpf_mean": round(m, 4),
                    "n": len(vals),
                    "argmax_ne_final_rate": round(dv[0] / dv[1], 4) if dv[1] else "",
                }
            )
        print(
            f"tau={tau:.2f} stale={rows[-2]['tpf_mean']:.3f} opt={rows[-1]['tpf_mean']:.3f} "
            f"div(stale)={rows[-2]['argmax_ne_final_rate']}"
        )
    with open(OUT / f"cf_{which}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
