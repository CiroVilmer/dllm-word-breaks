"""Where the time of the ft-es checkpoint 1 MGSM-es cells goes, from the bench traces. No GPU.

Reads `runs/<cell>/samples/*/{steps.jsonl,result.json}` of the M0, M1 and M2 cells (the bench ran
with step records: every batch forward timed with a CUDA sync around `model(...)` only, so
`t_forward_ms` is model time without the per-row harness work) and the timing job's
`results/ft-es/checkpoint-1/tables/timing/timing.csv` (record_steps=False). Writes to `data/`:

- `forward_times.csv`: batch forwards per model, role and batch size (n, mean, median, total).
- `decode_by_ctx.csv`: decode forwards at B = 32 by cache-length bin (128 tokens).
- `time_split.csv`: the timing job's seconds split into decode, commit and prefill model time
  (bench traces) and the rest (timing minus bench model time: harness, planner, block_view).
- `row_slots.csv`: decode row-slots that are active, idle in a block (the row's block is settled,
  others are not) or finished (kept in the batch, `finished_rows: keep`).
- `projections.csv`: hypotheses, not measurements: the M2 timing total if the adapter's extra
  time per decode forward shrank by a traffic factor (bf16 adapter, fused in-place LoRA, merged
  weights), and the decode model time with `finished_rows: drop` from a linear fit in rows.

Usage (repo root): python reports/experiment_3_ft_es/speed_options/analyze_traces.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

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
# Bytes moved per token per LoRA layer, summed over the 7 projections, by path [hypothesis: an
# op-by-op count of PEFT 0.22.0 `Linear.forward` (tuners/lora/layer.py L1177-1218) with
# d_in = 27648 and d_out = 30720 summed over q, k, v, o, gate, up, down; the r-wide tensors and the
# adapter weights are ignored].
D_IN, D_OUT = 27648, 30720
TRAFFIC = {
    # cast x to fp32 (r 2, w 4), lora_A reads it (4); lora_B writes (4), *scaling (r 4, w 4),
    # bf16 result + fp32 (r 2 + 4, w 4), .to(bf16) (r 4, w 2)
    "peft-fp32 (now)": 10 * D_IN + 24 * D_OUT,
    # no cast; lora_A reads x (2); lora_B writes (2), *scaling (r 2, w 2), add (r 2 + 2, w 2)
    "peft-bf16": 2 * D_IN + 12 * D_OUT,
    # lora_A reads x (2); addmm_ into the base output in place: reads and writes it (2 + 2)
    "fused-bf16": 2 * D_IN + 4 * D_OUT,
    # the bidirectional forward uses W + s*B@A: the same work as the base forward
    "merged-bf16": 0,
}


def load(run_dir: Path) -> tuple[dict, dict]:
    """batch -> fwd -> {role, t (ms per row record), rows, n_ctx}; batch -> slot -> row info."""
    fw: dict = defaultdict(
        lambda: defaultdict(lambda: {"role": None, "t": [], "rows": set(), "n_ctx": []})
    )
    rows: dict = defaultdict(dict)
    for sd in sorted((run_dir / "samples").iterdir()):
        res = json.loads((sd / "result.json").read_text(encoding="utf-8"))
        b = res["totals"]["batch"]
        bi, slot = b["batch_index"], b["slot"]
        steps = [json.loads(x) for x in (sd / "steps.jsonl").read_text().splitlines()]
        for s in steps:
            f = fw[bi][s["fwd"]]
            f["role"] = f["role"] or s["role"]
            if f["role"] != s["role"]:
                raise ValueError(f"{sd}: fwd {s['fwd']} has two roles")
            f["t"].append(s["cost"]["t_forward_ms"])
            f["rows"].add(slot)
            f["n_ctx"].append(s["cost"]["n_ctx"])
        rows[bi][slot] = {
            "batch_fwd": b["batch_fwd"],
            "last_fwd": max(s["fwd"] for s in steps),
            "decode_fwds": {s["fwd"] for s in steps if s["role"] == "decode"},
        }
    for bi, fws in fw.items():
        want = next(iter(rows[bi].values()))["batch_fwd"]
        if len(fws) != want:
            raise ValueError(f"{run_dir.name} batch {bi}: {len(fws)} forwards, result says {want}")
        if any(max(f["t"]) != min(f["t"]) for f in fws.values()):
            raise ValueError(f"{run_dir.name} batch {bi}: rows disagree on a forward's time")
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


def block_starts(fws: dict) -> dict[int, int]:
    """decode fwd -> first decode fwd of its block (blocks are separated by commit/prefill)."""
    out, start = {}, None
    for fi in sorted(fws):
        if fws[fi]["role"] != "decode":
            start = None
            continue
        start = fi if start is None else start
        out[fi] = start
    return out


def main() -> None:
    timing = timing_totals()
    times, ctx_rows, split, slots, data = [], [], [], [], {}
    for name, cell in CELLS.items():
        fw, rows = load(RUNS / cell)
        by: dict = defaultdict(list)
        ctx: dict = defaultdict(list)
        for bi, fws in fw.items():
            bsz = len(rows[bi])
            for f in fws.values():
                by[(f["role"], bsz)].append(f["t"][0])
                if f["role"] == "decode" and bsz == 32:
                    ctx[max(f["n_ctx"]) // 128 * 128].append(f["t"][0])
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
        for k, v in sorted(ctx.items()):
            ctx_rows.append(
                {"model": name, "ctx_bin": k, "n": len(v), "mean_ms": round(st.mean(v), 2)}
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
        data[name] = (fw, rows, by)

    proj = []
    m0 = timing["M0"]
    dec = {m: {b: st.mean(data[m][2][("decode", b)]) for b in (8, 32)} for m in ("M0", "M2")}
    extra = {b: dec["M2"][b] - dec["M0"][b] for b in (8, 32)}
    n_dec = {b: len(data["M2"][2][("decode", b)]) for b in (8, 32)}
    extra_s = sum(extra[b] * n_dec[b] for b in (8, 32)) / 1000
    base = TRAFFIC["peft-fp32 (now)"]
    for path, traffic in TRAFFIC.items():
        t = timing["M2"] - extra_s * (1 - traffic / base)
        proj.append(
            {
                "kind": "adapter path (B = 32, keep)",
                "variant": path,
                "extra_ms_per_decode_fwd_b32": round(extra[32] * traffic / base, 1),
                "m2_timing_s": round(t, 1),
                "ratio_to_m0": round(t / m0, 3),
            }
        )
    for name in ("M0", "M2"):
        fw, rows, _ = data[name]
        c1 = (dec[name][32] - dec[name][8]) / 24
        c0 = dec[name][8] - 8 * c1
        keep = drop = 0.0
        for bi, fws in fw.items():
            for _fi, bs in block_starts(fws).items():
                alive = sum(1 for r in rows[bi].values() if r["last_fwd"] >= bs)
                keep += c0 + c1 * len(rows[bi])
                drop += c0 + c1 * alive
        proj.append(
            {
                "kind": "finished_rows drop (decode model time)",
                "variant": name,
                "extra_ms_per_decode_fwd_b32": "",
                "m2_timing_s": f"keep {keep / 1000:.1f} -> drop {drop / 1000:.1f}",
                "ratio_to_m0": f"x{drop / keep:.2f} (c0 {c0:.1f} ms, c1 {c1:.2f} ms/row)",
            }
        )

    write("forward_times.csv", times)
    write("decode_by_ctx.csv", ctx_rows)
    write("time_split.csv", split)
    write("row_slots.csv", slots)
    write("projections.csv", proj)
    for name, rows_ in (("time_split", split), ("row_slots", slots), ("projections", proj)):
        print(f"--- {name}")
        for r in rows_:
            print("  ", r)


if __name__ == "__main__":
    main()
