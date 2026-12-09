# ruff: noqa: E501
"""Derived tables of the ft-es speed report (phase 1 and phase 2). Run from the repository root:

    uv run python reports/experiment_3_ft_es/speed_options/derive.py

Reads the results of the speed plan (results/ft-es/speed/fwd-bench/, phase2-b32/, phase2-b1/), the
per-batch timing of phase 2 (runs/speed/ft-es-phase2/*.csv, gitignored) and the trace tables of this
folder, and writes data/*.csv (listed in README.md). Every printed number of build_pdf.py is a cell of
one of these files or of a results file; check_numbers.py recomputes the derived files from the raw
inputs with the standard library and compares them cell by cell.

Conventions: a ratio is a time over the time of M0 under the SAME policy (keep, drop or compactación)
and the same B, unless the name says "today" (M0 with keep at B = 32, the run of checkpoint 1's timing
job). Mean = mean of the two passes; totals are the sum of the batch times. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE / "data"
FWD = ROOT / "results/ft-es/speed/fwd-bench"
P2 = {32: ROOT / "results/ft-es/speed/phase2-b32", 1: ROOT / "results/ft-es/speed/phase2-b1"}
RUNS = {32: ROOT / "runs/speed/ft-es-phase2/b32.csv", 1: ROOT / "runs/speed/ft-es-phase2/b1.csv"}
BASE = "nemotron-labs-diffusion-3b"

# impl key (fwd-bench and lora_impl) -> printed variant name
VARIANT = {
    "none": "M0",
    "peft-fp32": "PEFT fp32 (hoy)",
    "peft-bf16": "PEFT bf16",
    "fused-bf16": "fusionado en el lugar",
    "merged-bf16": "pesos fusionados",
}
POLICY = {("all", "keep"): "keep", ("all", "drop"): "drop", ("active", "keep"): "compactación"}
ELEMENTWISE = {
    "add",
    "add_",
    "sub",
    "sub_",
    "mul",
    "mul_",
    "div",
    "div_",
    "silu",
    "pow",
    "mean",
    "neg",
    "where",
    "sigmoid",
    "rsqrt",
    "exp",
    "sum",
    "sqrt",
    "softmax",
    "_softmax",
    "masked_fill",
    "masked_fill_",
    "addcmul",
}
CATEGORIES = ["GEMM", "atención", "elementwise", "copias y casts", "otros"]


def read(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write(name: str, header: list[str], rows: list[dict]) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / name, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in header})
    print(f"wrote data/{name} ({len(rows)} rows)")


def f(x: float) -> str:
    return repr(float(x))


# ---------------------------------------------------------------- phase 1: forward timing
def fwd_timing() -> list[dict]:
    groups: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in read(FWD / "timing.csv"):
        key = (r["impl"], r["policy"], int(r["B"]), int(r["ctx_actual"]))
        groups[key][int(r["round"])] = r
    mean = {}
    for key, rounds in groups.items():
        assert sorted(rounds) == [1, 2], key
        mean[key] = (float(rounds[1]["median_ms"]) + float(rounds[2]["median_ms"])) / 2
    out = []
    for key in sorted(groups, key=lambda k: (k[1], k[2], k[3], k[0])):
        impl, policy, B, ctx = key
        base = mean[("none", policy, B, ctx)]
        rounds = groups[key]
        out.append(
            {
                "variant": VARIANT[impl],
                "impl": impl,
                "policy": policy,
                "B": B,
                "ctx": ctx,
                "round1_ms": f(rounds[1]["median_ms"]),
                "round2_ms": f(rounds[2]["median_ms"]),
                "mean_ms": f(mean[key]),
                "extra_vs_m0_ms": f(mean[key] - base),
                "ratio_vs_m0": f(mean[key] / base),
                "max_mem_gib": f(
                    max(float(rounds[1]["max_mem_gib"]), float(rounds[2]["max_mem_gib"]))
                ),
                "sm_mhz": rounds[1]["sm_mhz"],
                "throttle": rounds[1]["throttle"],
            }
        )
    return out


# ---------------------------------------------------------------- phase 1: profiler
PROFILE_FILES = {
    "none": "profile_m0.txt",
    "peft-fp32": "profile_peft-fp32.txt",
    "peft-bf16": "profile_peft-bf16.txt",
    "fused-bf16": "profile_fused-bf16.txt",
    "merged-bf16": "profile_merged-bf16.txt",
}
_UNIT = {"us": 1e-3, "ms": 1.0, "s": 1e3}


def _ms(text: str) -> float:
    m = re.fullmatch(r"([\d.]+)(us|ms|s)", text)
    return float(m.group(1)) * _UNIT[m.group(2)]


def category(name: str) -> str | None:
    """aten rows carry the self CUDA time of their own kernels and partition the CUDA total (coverage
    ~99-100 %). The kernel rows (void ..., ampere_...) repeat that time under the op, so they are not
    counted. "Command Buffer Full" is not kernel time: its percentage overlaps the aten rows (the
    listed percentages add to more than 100 % with it), so it is left out and reported apart."""
    if not name.startswith("aten::"):
        return None
    op = name[len("aten::") :]
    if op in ("mm", "addmm", "bmm"):
        return "GEMM"
    if "attention" in op or "scaled_dot_product" in op:
        return "atención"
    if op in ("copy_", "clone", "cat", "_to_copy", "to", "contiguous"):
        return "copias y casts"
    if op in ELEMENTWISE:
        return "elementwise"
    return "otros"


def profile() -> tuple[list[dict], list[dict]]:
    by_cat, totals = [], []
    for impl, fname in PROFILE_FILES.items():
        text = (FWD / fname).read_text(encoding="utf-8").splitlines()
        footer = [ln for ln in text if ln.startswith("Self CUDA time total:")]
        assert len(footer) == 1, fname
        total = _ms(footer[0].split(":", 1)[1].strip())
        sums: dict[str, float] = defaultdict(float)
        for ln in text:
            parts = re.split(r"\s{2,}", ln.strip())
            if len(parts) != 11 or parts[0].startswith("-") or parts[0] == "Name":
                continue
            cat = category(parts[0])
            if cat is None:
                continue
            sums[cat] += _ms(parts[6])
        counted = sum(sums.values())
        totals.append(
            {
                "variant": VARIANT[impl],
                "impl": impl,
                "self_cuda_total_ms": f(total),
                "counted_ms": f(counted),
                "coverage": f(counted / total),
            }
        )
        for cat in CATEGORIES:
            by_cat.append(
                {
                    "variant": VARIANT[impl],
                    "impl": impl,
                    "category": cat,
                    "self_cuda_ms": f(sums[cat]),
                    "share_of_total": f(sums[cat] / total),
                }
            )
    return by_cat, totals


# ---------------------------------------------------------------- phase 2: end to end
def phase2_speed() -> list[dict]:
    rows = []
    for B in (32, 1):
        raw = read(P2[B] / "speed.csv")
        cells = {}
        for r in raw:
            variant = "M0" if r["model"] == BASE else VARIANT[r["lora_impl"]]
            policy = POLICY[(r["decode_rows"], r["finished_rows"])]
            cells[(variant, policy)] = {
                "total_s_p1": float(r["total_s_p1"]),
                "total_s_p2": float(r["total_s_p2"]),
                "total_s_mean": float(r["total_s_mean"]),
                "n": int(r["n_samples"]),
                "s_p1": float(r["s_per_sample_p1"]),
                "s_p2": float(r["s_per_sample_p2"]),
                "s_mean": float(r["s_per_sample_mean"]),
                "mem": max(float(r["peak_mem_gib_p1"]), float(r["peak_mem_gib_p2"])),
            }
        today = cells[("M0", "keep")]["total_s_mean"]
        for (variant, policy), c in cells.items():
            ref = cells[("M0", policy)] if ("M0", policy) in cells else None
            rows.append(
                {
                    "B": B,
                    "variant": variant,
                    "policy": policy,
                    "n": c["n"],
                    "total_s_p1": f(c["total_s_p1"]),
                    "total_s_p2": f(c["total_s_p2"]),
                    "total_s_mean": f(c["total_s_mean"]),
                    "s_per_sample_p1": f(c["s_p1"]),
                    "s_per_sample_p2": f(c["s_p2"]),
                    "s_per_sample_mean": f(c["s_mean"]),
                    "ratio_same_p1": f(c["total_s_p1"] / ref["total_s_p1"]) if ref else "",
                    "ratio_same_p2": f(c["total_s_p2"] / ref["total_s_p2"]) if ref else "",
                    "ratio_same_mean": f(c["total_s_mean"] / ref["total_s_mean"]) if ref else "",
                    "ratio_today_mean": f(c["total_s_mean"] / today) if B == 32 else "",
                    "peak_mem_gib": f(c["mem"]),
                }
            )
    return rows


def phase2_batches() -> list[dict]:
    out = []
    for B in (32, 1):
        items = read(P2[B] / "items.csv")
        fwd: dict[tuple, set] = defaultdict(set)
        for r in items:
            fwd[(r["pass"], r["config_id"], r["batch_index"])].add(int(r["batch_fwd"]))
        assert all(len(v) == 1 for v in fwd.values())
        for r in read(RUNS[B]):
            key = (r["pass"], r["config_id"], r["batch_index"])
            bf = next(iter(fwd[key]))
            variant = "M0" if r["model"] == BASE else VARIANT[r["lora_impl"]]
            policy = POLICY[(r["decode_rows"], r["finished_rows"])]
            el = float(r["elapsed_s"])
            out.append(
                {
                    "B": B,
                    "pass": r["pass"],
                    "variant": variant,
                    "policy": policy,
                    "batch_index": r["batch_index"],
                    "n_samples": r["n_samples"],
                    "elapsed_s": f(el),
                    "batch_fwd": bf,
                    "s_per_fwd": f(el / bf),
                }
            )
    return out


def phase2_decomposition(batches: list[dict]) -> list[dict]:
    agg: dict[tuple, dict] = {}
    for B in (32, 1):
        for variant, policy in {(b["variant"], b["policy"]) for b in batches if b["B"] == B}:
            sel = [
                b
                for b in batches
                if b["B"] == B and b["variant"] == variant and b["policy"] == policy
            ]
            per_pass: dict[str, float] = defaultdict(float)
            fwd_pass: dict[str, int] = defaultdict(int)
            for b in sel:
                per_pass[b["pass"]] += float(b["elapsed_s"])
                fwd_pass[b["pass"]] += int(b["batch_fwd"])
            assert len(set(fwd_pass.values())) == 1, (B, variant, policy, dict(fwd_pass))
            total = sum(per_pass.values()) / len(per_pass)
            agg[(B, variant, policy)] = {"total": total, "fwd": next(iter(fwd_pass.values()))}
    out = []
    for (B, variant, policy), a in sorted(
        agg.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])
    ):
        same = agg[(B, "M0", policy)]
        keep = agg[(B, variant, "keep")]
        spf = a["total"] / a["fwd"]
        out.append(
            {
                "B": B,
                "variant": variant,
                "policy": policy,
                "batch_forwards": a["fwd"],
                "total_s_mean": f(a["total"]),
                "s_per_fwd": f(spf),
                "ratio_total_same": f(a["total"] / same["total"]),
                "ratio_forwards_same": f(a["fwd"] / same["fwd"]),
                "ratio_spf_same": f(spf / (same["total"] / same["fwd"])),
                "ratio_total_vs_keep": f(a["total"] / keep["total"]),
                "ratio_forwards_vs_keep": f(a["fwd"] / keep["fwd"]),
                "ratio_spf_vs_keep": f(spf / (keep["total"] / keep["fwd"])),
            }
        )
    return out


# ---------------------------------------------------------------- headline and projections
def projection() -> list[dict]:
    rows = []
    for r in read(DATA / "phase1_projection.csv"):
        if r["model"] == "M0":
            continue
        pol = {"keep": "keep", "drop": "drop", "compact": "compactación"}[r["policy"]]
        rows.append(
            {
                "variant": VARIANT[r["impl"]],
                "impl": r["impl"],
                "policy": pol,
                "decode_s": r["decode_s"],
                "total_s": r["total_s"],
                "ratio_proj_same": r["ratio_to_m0_same_policy"],
            }
        )
    return rows


def headline(speed: list[dict], proj: list[dict]) -> list[dict]:
    def sp(B, variant, policy):
        for r in speed:
            if int(r["B"]) == B and r["variant"] == variant and r["policy"] == policy:
                return r
        return None

    def pj(variant, policy):
        for r in proj:
            if r["variant"] == variant and r["policy"] == policy:
                return r
        return None

    regimes = [
        (32, "keep", "B = 32, keep"),
        (32, "drop", "B = 32, drop"),
        (32, "compactación", "B = 32, compactación"),
        (1, "keep", "B = 1"),
    ]
    out = []
    for variant in ("PEFT fp32 (hoy)", "PEFT bf16", "fusionado en el lugar", "pesos fusionados"):
        for B, policy, label in regimes:
            if variant == "PEFT bf16":
                if B == 1:
                    continue
                p = pj(variant, policy)
                ratio, basis, today = p["ratio_proj_same"], "proyección [hipótesis]", ""
                if B == 32:
                    today = f(float(p["total_s"]) / float(sp(32, "M0", "keep")["total_s_mean"]))
                out.append(
                    {
                        "alternative": variant,
                        "regime": label,
                        "B": B,
                        "policy": policy,
                        "ratio_same": ratio,
                        "basis": basis,
                        "ratio_today": today,
                    }
                )
                continue
            r = sp(B, variant, policy)
            if r is None:
                out.append(
                    {
                        "alternative": variant,
                        "regime": label,
                        "B": B,
                        "policy": policy,
                        "ratio_same": "",
                        "basis": "no medido",
                        "ratio_today": "",
                    }
                )
                continue
            out.append(
                {
                    "alternative": variant,
                    "regime": label,
                    "B": B,
                    "policy": policy,
                    "ratio_same": r["ratio_same_mean"],
                    "basis": "medido",
                    "ratio_today": r["ratio_today_mean"],
                }
            )
    return out


def projection_vs_measured(speed: list[dict], proj: list[dict]) -> list[dict]:
    out = []
    for p in proj:
        if p["variant"] == "PEFT bf16":
            continue
        m = [
            r
            for r in speed
            if r["B"] == 32 and r["variant"] == p["variant"] and r["policy"] == p["policy"]
        ]
        if not m:
            continue
        pm = float(m[0]["ratio_same_mean"])
        pr = float(p["ratio_proj_same"])
        out.append(
            {
                "variant": p["variant"],
                "policy": p["policy"],
                "projected_ratio": f(pr),
                "measured_ratio": f(pm),
                "measured_minus_projected": f(pm - pr),
            }
        )
    return out


def row_slots() -> list[dict]:
    out = []
    for r in read(DATA / "row_slots.csv"):
        a, idle, fin = float(r["active"]), float(r["idle_in_block"]), float(r["finished"])
        for policy, (sa, si, sf) in {
            "keep": (a, idle, fin),
            "drop": (a / (a + idle), idle / (a + idle), 0.0),
            "compactación": (1.0, 0.0, 0.0),
        }.items():
            per_fwd = {"keep": 1.0, "drop": a + idle, "compactación": a}[policy]
            out.append(
                {
                    "model": r["model"],
                    "policy": policy,
                    "active": f(sa),
                    "idle_in_block": f(si),
                    "finished": f(sf),
                    "rows_per_forward_vs_keep": f(per_fwd),
                }
            )
    return out


def merge_summary() -> list[dict]:
    rows = read(DATA / "merge_precision.csv")
    cols = [
        "delta_lost_share",
        "peft_bf16_vs_fp32_diff_share",
        "fused_bf16_vs_fp32_diff_share",
        "merged_bf16_vs_fp32_diff_share",
        "peft_bf16_vs_fp32_over_fp32_err",
        "fused_bf16_vs_fp32_over_fp32_err",
        "merged_bf16_vs_fp32_over_fp32_err",
        "peft_bf16_err_over_out",
        "fused_bf16_err_over_out",
        "merged_bf16_err_over_out",
        "peft_fp32_err_over_out",
        "delta_cos",
        "dW_ulps_median",
    ]
    out = []
    for c in cols:
        vals = [float(r[c]) for r in rows]
        out.append(
            {
                "column": c,
                "n": len(vals),
                "min": f(min(vals)),
                "median": f(statistics.median(vals)),
                "max": f(max(vals)),
            }
        )
    return out


def validation(speed: list[dict]) -> list[dict]:
    """Phase 2 against checkpoint 1's timing job (same items, same batches, same protocol): total
    seconds of M0 and M2 with keep at B = 32."""
    c1: dict[str, float] = defaultdict(float)
    for r in read(ROOT / "results/ft-es/checkpoint-1/tables/timing/timing.csv"):
        c1[r["model"]] += float(r["elapsed_s"])
    out = []
    for _model, variant, key in (
        (BASE, "M0", "nemotron-labs-diffusion-3b"),
        (BASE + "-ft-m2", "PEFT fp32 (hoy)", "nemotron-labs-diffusion-3b-ft-m2"),
    ):
        r = next(
            x for x in speed if x["B"] == 32 and x["variant"] == variant and x["policy"] == "keep"
        )
        out.append(
            {
                "variant": variant,
                "checkpoint1_total_s": f(c1[key]),
                "phase2_total_s_mean": r["total_s_mean"],
                "ratio_phase2_over_checkpoint1": f(float(r["total_s_mean"]) / c1[key]),
            }
        )
    return out


def design() -> list[dict]:
    """Counts of the design, read from the raw files (printed as constants in the report)."""
    man = __import__("json").loads((FWD / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for B in (32, 1):
        items = read(P2[B] / "items.csv")
        out[f"itens_b{B}"] = len({r["item_id"] for r in items})
        out[f"lotes_b{B}"] = len({r["batch_index"] for r in items})
        out[f"configs_b{B}"] = len({r["config_id"] for r in items})
        out[f"pasadas_b{B}"] = len({r["pass"] for r in items})
    out["remuestreos"] = int(read(P2[32] / "differences.csv")[0]["n_resamples"])
    out["calentamiento"] = int(man["settings"]["warmup"])
    out["medidos"] = int(man["settings"]["repeats"])
    out["rondas"] = int(man["settings"]["rounds"])
    out["estados_fidelidad"] = int(man["settings"]["fidelity_max"])
    return [{"key": k, "value": str(v)} for k, v in out.items()]


def fwd_memory() -> list[dict]:
    """Peak memory of the phase 1 run per variant (max over every timed row) and the resident base."""
    peak: dict[str, float] = {}
    base: dict[str, float] = {}
    for r in read(FWD / "timing.csv"):
        peak[r["impl"]] = max(peak.get(r["impl"], 0.0), float(r["max_mem_gib"]))
        base.setdefault(r["impl"], float(r["mem_base_gib"]))
    return [
        {"variant": VARIANT[i], "impl": i, "peak_run_gib": f(peak[i]), "base_gib": f(base[i])}
        for i in ("none", "peft-fp32", "peft-bf16", "fused-bf16", "merged-bf16")
    ]


def main() -> None:
    write(
        "fwd_timing.csv",
        [
            "variant",
            "impl",
            "policy",
            "B",
            "ctx",
            "round1_ms",
            "round2_ms",
            "mean_ms",
            "extra_vs_m0_ms",
            "ratio_vs_m0",
            "max_mem_gib",
            "sm_mhz",
            "throttle",
        ],
        fwd_timing(),
    )
    by_cat, totals = profile()
    write(
        "fwd_profile.csv", ["variant", "impl", "category", "self_cuda_ms", "share_of_total"], by_cat
    )
    write(
        "fwd_profile_total.csv",
        ["variant", "impl", "self_cuda_total_ms", "counted_ms", "coverage"],
        totals,
    )
    speed = phase2_speed()
    write(
        "phase2_speed.csv",
        [
            "B",
            "variant",
            "policy",
            "n",
            "total_s_p1",
            "total_s_p2",
            "total_s_mean",
            "s_per_sample_p1",
            "s_per_sample_p2",
            "s_per_sample_mean",
            "ratio_same_p1",
            "ratio_same_p2",
            "ratio_same_mean",
            "ratio_today_mean",
            "peak_mem_gib",
        ],
        speed,
    )
    batches = phase2_batches()
    write(
        "phase2_batches.csv",
        [
            "B",
            "pass",
            "variant",
            "policy",
            "batch_index",
            "n_samples",
            "elapsed_s",
            "batch_fwd",
            "s_per_fwd",
        ],
        batches,
    )
    write(
        "phase2_decomposition.csv",
        [
            "B",
            "variant",
            "policy",
            "batch_forwards",
            "total_s_mean",
            "s_per_fwd",
            "ratio_total_same",
            "ratio_forwards_same",
            "ratio_spf_same",
            "ratio_total_vs_keep",
            "ratio_forwards_vs_keep",
            "ratio_spf_vs_keep",
        ],
        phase2_decomposition(batches),
    )
    proj = projection()
    write(
        "headline.csv",
        ["alternative", "regime", "B", "policy", "ratio_same", "basis", "ratio_today"],
        headline(speed, proj),
    )
    write(
        "projection_vs_measured.csv",
        ["variant", "policy", "projected_ratio", "measured_ratio", "measured_minus_projected"],
        projection_vs_measured(speed, proj),
    )
    write(
        "row_slots_policy.csv",
        ["model", "policy", "active", "idle_in_block", "finished", "rows_per_forward_vs_keep"],
        row_slots(),
    )
    write("merge_precision_summary.csv", ["column", "n", "min", "median", "max"], merge_summary())
    write("design.csv", ["key", "value"], design())
    write("fwd_memory.csv", ["variant", "impl", "peak_run_gib", "base_gib"], fwd_memory())
    write(
        "validation.csv",
        ["variant", "checkpoint1_total_s", "phase2_total_s_mean", "ratio_phase2_over_checkpoint1"],
        validation(speed),
    )


if __name__ == "__main__":
    main()
