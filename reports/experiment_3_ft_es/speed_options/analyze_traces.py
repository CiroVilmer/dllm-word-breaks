"""Where the time of the ft-es checkpoint 1 MGSM-es cells goes, from the bench traces. No GPU.

Reads `runs/<cell>/samples/*/{steps.jsonl,result.json}` of the M0, M1 and M2 cells (the bench ran
with step records: every batch forward timed with a CUDA sync around `model(...)` only, so
`t_forward_ms` is model time without the per-row harness work) and the timing job's
`results/ft-es/checkpoint-1/tables/timing/timing.csv` (record_steps=False). Writes to `data/`:

- `forward_times.csv`: batch forwards per model, role and batch size (n, mean, median, total).
- `decode_by_ctx.csv`: decode forwards by batch size and physical cache-length bin (128 tokens).
  The physical cache length before a decode forward is the batch's padded prompt width plus 32
  per committed block, the same for every row; a step's recorded `n_ctx` is row-local (no left
  padding) and includes the 32 query positions, so it is converted:
  physical = n_ctx - 32 + (batch width - the row's prompt length).
- `time_split.csv`: the timing job's seconds split into decode, commit and prefill model time
  (bench traces) and the rest (timing minus bench model time: harness, planner, block_view).
- `row_slots.csv`: decode row-slots that are active, idle in a block (the row's block is settled,
  others are not) or finished (kept in the batch, `finished_rows: keep`).
- `decode_fit.csv`: per model, a least-squares fit of decode model time per forward,
  t = a + b * rows + c * rows * physical cache length (ms), on every decode forward of the 7
  batches (B = 8 and B = 32; rows = the batch size, since `keep` feeds every row).
- `projections.csv`: hypotheses, not measurements. Timing totals per model and adapter path
  under three batch policies: `keep` (now), `drop` (rows removed after the block in which they
  finished) and `compact` (each denoise forward runs only the active rows, the cache rows
  selected per forward; commits unchanged). The fit gives each policy's decode time relative to
  its own prediction for `keep`, applied to the measured decode time; extrapolating below 8 rows
  is outside the fitted data. The adapter paths scale M2's fitted extra time per forward
  (M2 fit minus M0 fit) by a traffic factor (TRAFFIC below); `merged-bf16` uses M0's fit.
  `compact` adds a cache-copy cost per forward (COPY_GBS below).

Usage (repo root): uv run python reports/experiment_3_ft_es/speed_options/analyze_traces.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "data"
RUNS = ROOT / "runs"
TIMING = ROOT / "results/ft-es/checkpoint-1/tables/timing/timing.csv"
CELLS = {
    "M0": "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ptau0.9-b32-s0",
    "M1": "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-s0",
    "M2": "ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0",
}
TIMING_KEYS = {
    "nemotron-labs-diffusion-3b": "M0",
    "nemotron-labs-diffusion-3b-ft-m1": "M1",
    "nemotron-labs-diffusion-3b-ft-m2": "M2",
}
BLOCK = 32
# Bytes moved per token per LoRA layer, summed over the 7 projections, by path [hypothesis: an
# op-by-op count of PEFT 0.22.0 `Linear.forward` (tuners/lora/layer.py L1177-1218). d_in summed
# over q, k, v, o, gate, up, down = 5 * 3072 + 4096 + 9216; d_out = 4096 + 2 * 1024 + 3072 +
# 2 * 9216 + 3072. The r-wide tensors and the adapter weights are ignored.]
D_IN, D_OUT = 28672, 30720
TRAFFIC = {
    # cast x to fp32 (r 2, w 4), lora_A reads it (4): 10 * d_in. lora_B writes (4), *scaling
    # (r 4, w 4), bf16 result + fp32 (r 2 + 4, w 4), .to(bf16) (r 4, w 2): 28 * d_out
    "peft-fp32 (now)": 10 * D_IN + 28 * D_OUT,
    # no cast; lora_A reads x (2). lora_B writes (2), *scaling (r 2, w 2), add (r 2 + 2, w 2)
    "peft-bf16": 2 * D_IN + 12 * D_OUT,
    # lora_A reads x (2); addmm_ into the base output in place: reads and writes it (2 + 2)
    "fused-bf16": 2 * D_IN + 4 * D_OUT,
    # the bidirectional forward uses W + s*B@A: the same work as the base forward
    "merged-bf16": 0,
}
# `compact` copies the selected rows' K and V each denoise forward: 26 layers x (K, V) x rows x
# cache length x 1024 (8 KV heads x 128) x 2 bytes, read and written [hypothesis: index_select
# on the cache, ~300 GB/s].
N_LAYERS, KV_DIM, COPY_GBS = 26, 1024, 300.0


def load(run_dir: Path) -> tuple[dict, dict]:
    """batch -> fwd -> {role, t, rows, phys}; batch -> slot -> row info."""
    fw: dict = defaultdict(
        lambda: defaultdict(lambda: {"role": None, "t": [], "rows": set(), "phys": set()})
    )
    rows: dict = defaultdict(dict)
    samples = []
    for sd in sorted((run_dir / "samples").iterdir()):
        res = json.loads((sd / "result.json").read_text(encoding="utf-8"))
        steps = [json.loads(x) for x in (sd / "steps.jsonl").read_text().splitlines()]
        samples.append((sd, res, steps))
    width: dict = defaultdict(int)
    for _sd, res, _steps in samples:
        bi = res["totals"]["batch"]["batch_index"]
        width[bi] = max(width[bi], len(res["prompt_ids"]))
    for sd, res, steps in samples:
        b = res["totals"]["batch"]
        bi, slot = b["batch_index"], b["slot"]
        pad = width[bi] - len(res["prompt_ids"])
        for s in steps:
            f = fw[bi][s["fwd"]]
            f["role"] = f["role"] or s["role"]
            if f["role"] != s["role"]:
                raise ValueError(f"{sd}: fwd {s['fwd']} has two roles")
            f["t"].append(s["cost"]["t_forward_ms"])
            f["rows"].add(slot)
            if s["role"] == "decode":
                f["phys"].add(s["cost"]["n_ctx"] - BLOCK + pad)
        rows[bi][slot] = {
            "batch_fwd": b["batch_fwd"],
            "last_fwd": max(s["fwd"] for s in steps),
            "decode_fwds": {s["fwd"] for s in steps if s["role"] == "decode"},
        }
    for bi, fws in fw.items():
        want = next(iter(rows[bi].values()))["batch_fwd"]
        if len(fws) != want:
            raise ValueError(f"{run_dir.name} batch {bi}: {len(fws)} forwards, result says {want}")
        for fi, f in fws.items():
            if max(f["t"]) != min(f["t"]):
                raise ValueError(f"{run_dir.name} batch {bi}: rows disagree on fwd {fi}'s time")
            if f["role"] == "decode" and len(f["phys"]) != 1:
                raise ValueError(f"{run_dir.name} batch {bi} fwd {fi}: cache lengths {f['phys']}")
    return fw, rows


def timing_totals() -> dict[str, float]:
    tot: dict[str, float] = defaultdict(float)
    with TIMING.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tot[TIMING_KEYS[r["model"]]] += float(r["elapsed_s"])
    return dict(tot)


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def decode_forwards(fw: dict, rows: dict) -> list[dict]:
    """Every decode forward: batch size, active rows, rows alive under `drop`, cache length, ms."""
    out = []
    for bi, fws in fw.items():
        start = None
        for fi in sorted(fws):
            f = fws[fi]
            if f["role"] != "decode":
                start = None
                continue
            start = fi if start is None else start  # first decode forward of this block
            alive = sum(1 for r in rows[bi].values() if r["last_fwd"] >= start)
            out.append(
                {
                    "bsz": len(rows[bi]),
                    "active": len(f["rows"]),
                    "alive": alive,
                    "phys": next(iter(f["phys"])),
                    "ms": f["t"][0],
                }
            )
    return out


def fit(dec: list[dict]) -> np.ndarray:
    x = np.array([[1.0, d["bsz"], d["bsz"] * d["phys"]] for d in dec])
    y = np.array([d["ms"] for d in dec])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return coef


def predict(coef: np.ndarray, n_rows: int, phys: int) -> float:
    return float(coef[0] + coef[1] * n_rows + coef[2] * n_rows * phys)


def copy_ms(n_rows: int, phys: int) -> float:
    return 2 * N_LAYERS * 2 * n_rows * phys * KV_DIM * 2 / (COPY_GBS * 1e9) * 1000


def main() -> None:
    timing = timing_totals()
    times, ctx_rows, split, slots, fits, data = [], [], [], [], [], {}
    for name, cell in CELLS.items():
        fw, rows = load(RUNS / cell)
        by: dict = defaultdict(list)
        for bi, fws in fw.items():
            for f in fws.values():
                by[(f["role"], len(rows[bi]))].append(f["t"][0])
        for (role, bsz), v in sorted(by.items()):
            times.append(
                {
                    "model": name,
                    "role": role,
                    "batch_size": bsz,
                    "n": len(v),
                    "mean_ms": round(st.mean(v), 2),
                    "median_ms": round(st.median(v), 2),
                    "total_s": round(sum(v) / 1000, 2),
                }
            )
        dec = decode_forwards(fw, rows)
        ctx: dict = defaultdict(list)
        for d in dec:
            ctx[(d["bsz"], d["phys"] // 128 * 128)].append(d["ms"])
        for (bsz, k), v in sorted(ctx.items()):
            ctx_rows.append(
                {
                    "model": name,
                    "batch_size": bsz,
                    "phys_ctx_bin": k,
                    "n": len(v),
                    "mean_ms": round(st.mean(v), 2),
                }
            )
        role_s = {
            r: sum(sum(v) for (rr, _), v in by.items() if rr == r) / 1000
            for r in ("decode", "commit", "prefill")
        }
        model_s = sum(role_s.values())
        n_fwd = sum(len(v) for v in by.values())
        split.append(
            {
                "model": name,
                "timing_s": round(timing[name], 1),
                **{f"{r}_s": round(s, 1) for r, s in role_s.items()},
                "other_s": round(timing[name] - model_s, 1),
                "other_share": round((timing[name] - model_s) / timing[name], 3),
                "other_ms_per_fwd": round((timing[name] - model_s) / n_fwd * 1000, 1),
                "n_batch_fwd": n_fwd,
            }
        )
        act = idle = fin = 0
        for bi, fws in fw.items():
            for fi, f in fws.items():
                if f["role"] != "decode":
                    continue
                for r in rows[bi].values():
                    if fi in r["decode_fwds"]:
                        act += 1
                    elif fi > r["last_fwd"]:
                        fin += 1
                    else:
                        idle += 1
        n = act + idle + fin
        slots.append(
            {
                "model": name,
                "active": round(act / n, 3),
                "idle_in_block": round(idle / n, 3),
                "finished": round(fin / n, 3),
                "row_slots": n,
            }
        )
        coef = fit(dec)
        resid = [d["ms"] - predict(coef, d["bsz"], d["phys"]) for d in dec]
        fits.append(
            {
                "model": name,
                "a_ms": round(coef[0], 2),
                "b_ms_per_row": round(coef[1], 3),
                "c_ms_per_row_per_1k_ctx": round(coef[2] * 1000, 3),
                "n_forwards": len(dec),
                "resid_sd_ms": round(st.pstdev(resid), 2),
                "pred_b1_ctx300_ms": round(predict(coef, 1, 300), 1),
            }
        )
        data[name] = {"dec": dec, "coef": coef, "decode_s": role_s["decode"]}

    proj = []
    c0, c2 = data["M0"]["coef"], data["M2"]["coef"]
    base_traffic = TRAFFIC["peft-fp32 (now)"]
    variants = [("M0", "M0", None)] + [("M2", "M2", p) for p in TRAFFIC]
    for policy in ("keep", "drop", "compact"):
        totals = {}
        for label, model, path in variants:
            dec = data[model]["dec"]
            coef = c0 if path is None else c0 + (c2 - c0) * TRAFFIC[path] / base_traffic
            ref = keep_now = pol = 0.0
            for d in dec:
                keep_now += predict(data[model]["coef"], d["bsz"], d["phys"])
                ref += predict(coef, d["bsz"], d["phys"])
                n_rows = {"keep": d["bsz"], "drop": d["alive"], "compact": d["active"]}[policy]
                pol += predict(coef, n_rows, d["phys"])
                if policy == "compact" and n_rows < d["bsz"]:
                    pol += copy_ms(n_rows, d["phys"])
            decode_s = data[model]["decode_s"] * pol / keep_now
            total = timing[model] - data[model]["decode_s"] + decode_s
            key = label if path is None else f"{label} {path}"
            totals[key] = total
            proj.append(
                {
                    "policy": policy,
                    "variant": key,
                    "decode_s": round(decode_s, 1),
                    "total_s": round(total, 1),
                    "ratio_to_m0_same_policy": "",
                    "ratio_to_m0_keep_now": round(total / timing["M0"], 3),
                }
            )
        for r in proj[-len(variants) :]:  # from the unrounded totals
            r["ratio_to_m0_same_policy"] = round(totals[r["variant"]] / totals["M0"], 3)

    write("forward_times.csv", times)
    write("decode_by_ctx.csv", ctx_rows)
    write("time_split.csv", split)
    write("row_slots.csv", slots)
    write("decode_fit.csv", fits)
    write("projections.csv", proj)
    for name, rows_ in (("decode_fit", fits), ("row_slots", slots), ("projections", proj)):
        print(f"--- {name}")
        for r in rows_:
            print("  ", r)


if __name__ == "__main__":
    main()
