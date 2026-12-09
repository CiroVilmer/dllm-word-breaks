# ruff: noqa: E501
"""Checks every number of the ft-es speed report. Run from the repository root after build_pdf.py:

    uv run --no-project --with reportlab --with pillow --with pypdf python reports/experiment_3_ft_es/speed_options/check_numbers.py

1. Replays build_pdf.py's story in memory (no PDF) and records every printed number with its locator.
   Each record is checked against its source with this file's own reader and formatter (standard
   library only, not build_pdf's code): a CSV cell, a ratio or difference of two cells, or a literal
   that must occur in its named file. The printed text must equal the recomputed text.
2. Every derived table of data/ (derive.py) is recomputed here from the raw inputs (results/, runs/)
   with its own code and compared cell by cell.
3. The PDF text (pypdf) must contain every registered text, and every number in it must be either
   registered or a structural number (section, figure and table numbers; the batch sizes; 0 and 100).
   Words, file names, dates and hex strings are not numbers here.
4. The qualitative claims of the text are asserted on the CSVs.
Reports the session facts (SES) that no file holds, without failing on them. Exits 1 on any failure.
Not reviewed by a human.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.append(
    str(ROOT / "reports" / "experiment_1")
)  # appended: experiment_1 has its own build_pdf.py

import build_pdf as BP  # noqa: E402

FAIL: list[str] = []
NOTES: list[str] = []
BASE = "nemotron-labs-diffusion-3b"
SD = HERE / "data"
RES = ROOT / "results/ft-es/speed"
RUNS = ROOT / "runs/speed/ft-es-phase2"


def fail(msg: str) -> None:
    FAIL.append(msg)


def read(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def cell(rel: str, col: str, sel: dict) -> str:
    hit = [r for r in read(ROOT / rel) if all(r[k] == v for k, v in sel.items())]
    if len(hit) != 1:
        raise SystemExit(f"{rel}: {len(hit)} rows for {sel}")
    return hit[0][col]


# ---------------------------------------------------------------- formatting, own copy
def dec(x: float, d: int) -> str:
    if round(x, d) == 0:
        x = 0.0
    txt = format(x, f",.{d}f")
    return txt.replace(",", " ").replace(".", ",").replace(" ", ".").replace("-", "−")


def fmt2(value: float, kind: str) -> str:
    signed = kind.endswith("s")
    k = kind[:-1] if signed else kind
    if k == "int":
        v, d = float(round(value)), 0
    elif k.startswith("arel"):
        v, d = abs(100 * (value - 1)), int(k[4:])
    elif k.startswith("rel"):
        v, d = 100 * (value - 1), int(k[3:])
    elif k.startswith("pc"):
        v, d = 100 * value, int(k[2:])
    elif k.startswith("inv"):
        v, d = 1 / value, int(k[3:])
    elif k.startswith("f"):
        v, d = value, int(k[1:])
    else:
        raise ValueError(kind)
    s = dec(v, d)
    if signed and not s.startswith("−") and s.strip("0,") != "":
        s = "+" + s
    return s


# ---------------------------------------------------------------- registry checks
def check_registry(reg: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in reg:
        counts[r["type"]] += 1
        t = r["type"]
        if t == "csv":
            raw = cell(r["src"], r["col"], r["sel"])
            want = raw if r["kind"] == "str" else fmt2(float(raw), r["kind"])
        elif t == "ratio":
            a = float(cell(r["src"], r["col"], r["num"]))
            b = float(cell(r["src"], r["col"], r["den"]))
            want = fmt2(a / b, r["kind"])
        elif t == "diff":
            a = float(cell(r["src"], r["col"], r["a"]))
            b = float(cell(r["src"], r["col"], r["b"]))
            want = fmt2(a - b, r["kind"])
        elif t == "lit":
            text = (ROOT / r["src"]).read_text(encoding="utf-8")
            if r["needle"] not in text:
                fail(f"LIT not in {r['src']}: {r['needle']!r}")
            want = r["text"]
        elif t == "ses":
            continue
        else:
            fail(f"unknown registry type {t}")
            continue
        if want != r["text"]:
            fail(
                f"registry mismatch ({t}): printed {r['text']!r}, recomputed {want!r} for {r.get('src', '')} {r.get('col', '')} {r.get('sel', r.get('num', ''))}"
            )
    return dict(counts)


# ---------------------------------------------------------------- derived tables, recomputed
def close(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y))


def compare_table(name: str, want_rows: list[dict], header: list[str], key: list[str]) -> None:
    """Rows are matched by their identifying columns (key), not by position."""
    got = read(SD / name)
    if list(got[0].keys()) != header:
        fail(f"{name}: header differs: {list(got[0].keys())} != {header}")
        return
    if len(got) != len(want_rows):
        fail(f"{name}: {len(got)} rows, recomputed {len(want_rows)}")
        return
    got = sorted(got, key=lambda r: tuple(r[k] for k in key))
    want_rows = sorted(want_rows, key=lambda r: tuple(r[k] for k in key))
    for i, (g, w) in enumerate(zip(got, want_rows, strict=True)):
        if any(g[k] != w[k] for k in key):
            fail(
                f"{name} row {i}: identifying columns differ {[g[k] for k in key]} vs {[w[k] for k in key]}"
            )
            continue
        for col in header:
            if col in w and not close(g[col], w[col]):
                fail(f"{name} row {i} col {col}: file {g[col]!r}, recomputed {w[col]!r}")


def fwd_timing_rows() -> list[dict]:
    rows = read(RES / "fwd-bench/timing.csv")
    grp: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        grp[(r["impl"], r["policy"], int(r["B"]), int(r["ctx_actual"]))][int(r["round"])] = r
    mean = {k: (float(v[1]["median_ms"]) + float(v[2]["median_ms"])) / 2 for k, v in grp.items()}
    label = {
        "none": "M0",
        "peft-fp32": "PEFT fp32 (hoy)",
        "peft-bf16": "PEFT bf16",
        "fused-bf16": "fusionado en el lugar",
        "merged-bf16": "pesos fusionados",
    }
    out = []
    for k in sorted(grp, key=lambda k: (k[1], k[2], k[3], k[0])):
        impl, pol, B, ctx = k
        base = mean[("none", pol, B, ctx)]
        out.append(
            {
                "variant": label[impl],
                "impl": impl,
                "policy": pol,
                "B": str(B),
                "ctx": str(ctx),
                "round1_ms": repr(float(grp[k][1]["median_ms"])),
                "round2_ms": repr(float(grp[k][2]["median_ms"])),
                "mean_ms": repr(mean[k]),
                "extra_vs_m0_ms": repr(mean[k] - base),
                "ratio_vs_m0": repr(mean[k] / base),
                "max_mem_gib": repr(
                    max(float(grp[k][1]["max_mem_gib"]), float(grp[k][2]["max_mem_gib"]))
                ),
                "sm_mhz": grp[k][1]["sm_mhz"],
                "throttle": grp[k][1]["throttle"],
            }
        )
    return out


POLICY = {("all", "keep"): "keep", ("all", "drop"): "drop", ("active", "keep"): "compactación"}
LABEL = {
    "peft-fp32": "PEFT fp32 (hoy)",
    "peft-bf16": "PEFT bf16",
    "fused-bf16": "fusionado en el lugar",
    "merged-bf16": "pesos fusionados",
}


def speed_rows() -> dict[tuple, dict]:
    out = {}
    for B in (32, 1):
        for r in read(RES / f"phase2-b{B}/speed.csv"):
            v = "M0" if r["model"] == BASE else LABEL[r["lora_impl"]]
            pol = POLICY[(r["decode_rows"], r["finished_rows"])]
            out[(str(B), v, pol)] = {
                "total_p1": float(r["total_s_p1"]),
                "total_p2": float(r["total_s_p2"]),
                "total_mean": float(r["total_s_mean"]),
                "n": int(r["n_samples"]),
                "mem": max(float(r["peak_mem_gib_p1"]), float(r["peak_mem_gib_p2"])),
            }
    return out


def phase2_speed_rows() -> list[dict]:
    sp = speed_rows()
    out = []
    for (B, v, pol), c in sorted(sp.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        ref = sp.get(("32" if B == "32" else "1", "M0", pol))
        ref_t = sp[(B, "M0", pol)] if ("M0", pol) and (B, "M0", pol) in sp else None
        today = sp[("32", "M0", "keep")]["total_mean"]
        out.append(
            {
                "B": B,
                "variant": v,
                "policy": pol,
                "n": str(c["n"]),
                "total_s_p1": repr(c["total_p1"]),
                "total_s_p2": repr(c["total_p2"]),
                "total_s_mean": repr(c["total_mean"]),
                "s_per_sample_p1": repr(c["total_p1"] / c["n"]),
                "s_per_sample_p2": repr(c["total_p2"] / c["n"]),
                "s_per_sample_mean": repr(c["total_mean"] / c["n"]),
                "ratio_same_p1": repr(c["total_p1"] / ref_t["total_p1"]) if ref_t else "",
                "ratio_same_p2": repr(c["total_p2"] / ref_t["total_p2"]) if ref_t else "",
                "ratio_same_mean": repr(c["total_mean"] / ref_t["total_mean"]) if ref_t else "",
                "ratio_today_mean": repr(c["total_mean"] / today) if B == "32" else "",
                "peak_mem_gib": repr(c["mem"]),
            }
        )
        _ = ref
    return out


def batches() -> dict[str, list[dict]]:
    out = {}
    for B in (32, 1):
        items = read(RES / f"phase2-b{B}/items.csv")
        fwd: dict[tuple, set] = defaultdict(set)
        for r in items:
            fwd[(r["pass"], r["config_id"], r["batch_index"])].add(int(r["batch_fwd"]))
        rows = []
        for r in read(RUNS / f"b{B}.csv"):
            bf = next(iter(fwd[(r["pass"], r["config_id"], r["batch_index"])]))
            v = "M0" if r["model"] == BASE else LABEL[r["lora_impl"]]
            pol = POLICY[(r["decode_rows"], r["finished_rows"])]
            rows.append(
                {
                    "B": B,
                    "pass": r["pass"],
                    "variant": v,
                    "policy": pol,
                    "elapsed": float(r["elapsed_s"]),
                    "fwd": bf,
                }
            )
        out[str(B)] = rows
    return out


def decomposition_rows() -> list[dict]:
    bt = batches()
    agg: dict[tuple, dict] = {}
    for B, rows in bt.items():
        keys = {(r["variant"], r["policy"]) for r in rows}
        for v, pol in keys:
            sel = [r for r in rows if r["variant"] == v and r["policy"] == pol]
            tot: dict[str, float] = defaultdict(float)
            fw: dict[str, int] = defaultdict(int)
            for r in sel:
                tot[r["pass"]] += r["elapsed"]
                fw[r["pass"]] += r["fwd"]
            assert len(set(fw.values())) == 1
            agg[(B, v, pol)] = {
                "total": sum(tot.values()) / len(tot),
                "fwd": next(iter(fw.values())),
            }
    out = []
    for (B, v, pol), a in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        same = agg[(B, "M0", pol)]
        keep = agg[(B, v, "keep")]
        spf = a["total"] / a["fwd"]
        out.append(
            {
                "B": B,
                "variant": v,
                "policy": pol,
                "batch_forwards": str(a["fwd"]),
                "total_s_mean": repr(a["total"]),
                "s_per_fwd": repr(spf),
                "ratio_total_same": repr(a["total"] / same["total"]),
                "ratio_forwards_same": repr(a["fwd"] / same["fwd"]),
                "ratio_spf_same": repr(spf / (same["total"] / same["fwd"])),
                "ratio_total_vs_keep": repr(a["total"] / keep["total"]),
                "ratio_forwards_vs_keep": repr(a["fwd"] / keep["fwd"]),
                "ratio_spf_vs_keep": repr(spf / (keep["total"] / keep["fwd"])),
            }
        )
    return out


def profile_rows() -> tuple[list[dict], list[dict]]:
    files = {
        "none": "profile_m0.txt",
        "peft-fp32": "profile_peft-fp32.txt",
        "peft-bf16": "profile_peft-bf16.txt",
        "fused-bf16": "profile_fused-bf16.txt",
        "merged-bf16": "profile_merged-bf16.txt",
    }
    unit = {"us": 1e-3, "ms": 1.0, "s": 1e3}
    cats_out, tot_out = [], []
    for impl, fn in files.items():
        lines = (RES / "fwd-bench" / fn).read_text(encoding="utf-8").splitlines()
        total = [
            float(re.search(r"([\d.]+)ms", ln).group(1))
            for ln in lines
            if ln.startswith("Self CUDA time total:")
        ][0]
        sums: dict[str, float] = defaultdict(float)
        for ln in lines:
            parts = re.split(r"\s{2,}", ln.strip())
            if len(parts) != 11 or parts[0] in ("Name",) or parts[0].startswith("-"):
                continue
            name = parts[0]
            if not name.startswith("aten::"):
                continue
            op = name[6:]
            m = re.fullmatch(r"([\d.]+)(us|ms|s)", parts[6])
            ms = float(m.group(1)) * unit[m.group(2)]
            if op in ("mm", "addmm", "bmm"):
                c = "GEMM"
            elif "attention" in op or "scaled_dot_product" in op:
                c = "atención"
            elif op in ("copy_", "clone", "cat", "_to_copy", "to", "contiguous"):
                c = "copias y casts"
            elif op in {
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
            }:
                c = "elementwise"
            else:
                c = "otros"
            sums[c] += ms
        counted = sum(sums.values())
        tot_out.append(
            {
                "variant": {
                    "none": "M0",
                    "peft-fp32": "PEFT fp32 (hoy)",
                    "peft-bf16": "PEFT bf16",
                    "fused-bf16": "fusionado en el lugar",
                    "merged-bf16": "pesos fusionados",
                }[impl],
                "impl": impl,
                "self_cuda_total_ms": repr(total),
                "counted_ms": repr(counted),
                "coverage": repr(counted / total),
            }
        )
        for c in ["GEMM", "atención", "elementwise", "copias y casts", "otros"]:
            cats_out.append(
                {
                    "variant": tot_out[-1]["variant"],
                    "impl": impl,
                    "category": c,
                    "self_cuda_ms": repr(sums[c]),
                    "share_of_total": repr(sums[c] / total),
                }
            )
    return cats_out, tot_out


def headline_rows(sp: list[dict]) -> list[dict]:
    proj = read(SD / "phase1_projection.csv")
    m = {(r["B"], r["variant"], r["policy"]): r for r in sp}
    out = []
    for variant in ("PEFT fp32 (hoy)", "PEFT bf16", "fusionado en el lugar", "pesos fusionados"):
        for B, pol in (("32", "keep"), ("32", "drop"), ("32", "compactación"), ("1", "keep")):
            if variant == "PEFT bf16":
                if B == "1":
                    continue
                p = [
                    r
                    for r in proj
                    if r["impl"] == "peft-bf16"
                    and {"keep": "keep", "drop": "drop", "compactación": "compact"}[pol]
                    == r["policy"]
                ][0]
                today = repr(float(p["total_s"]) / float(m[("32", "M0", "keep")]["total_s_mean"]))
                out.append(
                    {
                        "alternative": variant,
                        "B": B,
                        "policy": pol,
                        "ratio_same": p["ratio_to_m0_same_policy"],
                        "basis": "proyección [hipótesis]",
                        "ratio_today": today,
                    }
                )
                continue
            r = m.get((B, variant, pol))
            if r is None:
                out.append(
                    {
                        "alternative": variant,
                        "B": B,
                        "policy": pol,
                        "ratio_same": "",
                        "basis": "no medido",
                        "ratio_today": "",
                    }
                )
                continue
            out.append(
                {
                    "alternative": variant,
                    "B": B,
                    "policy": pol,
                    "ratio_same": r["ratio_same_mean"],
                    "basis": "medido",
                    "ratio_today": r["ratio_today_mean"],
                }
            )
    return out


def proj_rows(sp: list[dict]) -> list[dict]:
    proj = read(SD / "phase1_projection.csv")
    m = {(r["B"], r["variant"], r["policy"]): r for r in sp}
    pmap = {"keep": "keep", "drop": "drop", "compactación": "compact"}
    out = []
    names = {
        "peft-fp32": "PEFT fp32 (hoy)",
        "fused-bf16": "fusionado en el lugar",
        "merged-bf16": "pesos fusionados",
    }
    for p in proj:
        if p["impl"] not in names:
            continue
        pol = {v: k for k, v in pmap.items()}[p["policy"]]
        r = m.get(("32", names[p["impl"]], pol))
        if r is None:
            continue
        out.append(
            {
                "variant": names[p["impl"]],
                "policy": pol,
                "projected_ratio": p["ratio_to_m0_same_policy"],
                "measured_ratio": r["ratio_same_mean"],
                "measured_minus_projected": repr(
                    float(r["ratio_same_mean"]) - float(p["ratio_to_m0_same_policy"])
                ),
            }
        )
    return out


def check_derived() -> None:
    compare_table(
        "fwd_timing.csv",
        fwd_timing_rows(),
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
        ["impl", "policy", "B", "ctx"],
    )
    sp = phase2_speed_rows()
    compare_table(
        "phase2_speed.csv",
        sp,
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
        ["B", "variant", "policy"],
    )
    compare_table(
        "phase2_decomposition.csv",
        decomposition_rows(),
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
        ["B", "variant", "policy"],
    )
    cats, tots = profile_rows()
    compare_table(
        "fwd_profile.csv",
        cats,
        ["variant", "impl", "category", "self_cuda_ms", "share_of_total"],
        ["impl", "category"],
    )
    compare_table(
        "fwd_profile_total.csv",
        tots,
        ["variant", "impl", "self_cuda_total_ms", "counted_ms", "coverage"],
        ["impl"],
    )
    compare_table(
        "headline.csv",
        headline_rows(sp),
        ["alternative", "regime", "B", "policy", "ratio_same", "basis", "ratio_today"],
        ["alternative", "B", "policy"],
    )
    compare_table(
        "projection_vs_measured.csv",
        proj_rows(sp),
        ["variant", "policy", "projected_ratio", "measured_ratio", "measured_minus_projected"],
        ["variant", "policy"],
    )
    # row slots (model-level shares from the checkpoint 1 traces)
    rs = []
    for r in read(SD / "row_slots.csv"):
        a, idle, fin = float(r["active"]), float(r["idle_in_block"]), float(r["finished"])
        for pol, (sa, si, sf, per) in {
            "keep": (a, idle, fin, 1.0),
            "drop": (a / (a + idle), idle / (a + idle), 0.0, a + idle),
            "compactación": (1.0, 0.0, 0.0, a),
        }.items():
            rs.append(
                {
                    "model": r["model"],
                    "policy": pol,
                    "active": repr(sa),
                    "idle_in_block": repr(si),
                    "finished": repr(sf),
                    "rows_per_forward_vs_keep": repr(per),
                }
            )
    compare_table(
        "row_slots_policy.csv",
        rs,
        ["model", "policy", "active", "idle_in_block", "finished", "rows_per_forward_vs_keep"],
        ["model", "policy"],
    )
    # merge precision summary
    mp = read(SD / "merge_precision.csv")
    ms = []
    for c in [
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
    ]:
        vals = [float(r[c]) for r in mp]
        ms.append(
            {
                "column": c,
                "n": str(len(vals)),
                "min": repr(min(vals)),
                "median": repr(statistics.median(vals)),
                "max": repr(max(vals)),
            }
        )
    compare_table(
        "merge_precision_summary.csv", ms, ["column", "n", "min", "median", "max"], ["column"]
    )
    # run-wide peak memory and resident base per variant
    peak: dict[str, float] = {}
    base: dict[str, float] = {}
    for r in read(RES / "fwd-bench/timing.csv"):
        peak[r["impl"]] = max(peak.get(r["impl"], 0.0), float(r["max_mem_gib"]))
        base.setdefault(r["impl"], float(r["mem_base_gib"]))
    lab = {
        "none": "M0",
        "peft-fp32": "PEFT fp32 (hoy)",
        "peft-bf16": "PEFT bf16",
        "fused-bf16": "fusionado en el lugar",
        "merged-bf16": "pesos fusionados",
    }
    fm = [
        {"variant": lab[i], "impl": i, "peak_run_gib": repr(peak[i]), "base_gib": repr(base[i])}
        for i in ("none", "peft-fp32", "peft-bf16", "fused-bf16", "merged-bf16")
    ]
    compare_table("fwd_memory.csv", fm, ["variant", "impl", "peak_run_gib", "base_gib"], ["impl"])
    # validation and design
    tim: dict[str, float] = defaultdict(float)
    for r in read(ROOT / "results/ft-es/checkpoint-1/tables/timing/timing.csv"):
        tim[r["model"]] += float(r["elapsed_s"])
    val = []
    for v, key in (("M0", BASE), ("PEFT fp32 (hoy)", BASE + "-ft-m2")):
        t2 = next(x for x in sp if x["B"] == "32" and x["variant"] == v and x["policy"] == "keep")[
            "total_s_mean"
        ]
        val.append(
            {
                "variant": v,
                "checkpoint1_total_s": repr(tim[key]),
                "phase2_total_s_mean": t2,
                "ratio_phase2_over_checkpoint1": repr(float(t2) / tim[key]),
            }
        )
    compare_table(
        "validation.csv",
        val,
        ["variant", "checkpoint1_total_s", "phase2_total_s_mean", "ratio_phase2_over_checkpoint1"],
        ["variant"],
    )
    items = {B: read(RES / f"phase2-b{B}/items.csv") for B in (32, 1)}
    man = json.loads((RES / "fwd-bench/manifest.json").read_text(encoding="utf-8"))
    de = []
    for B in (32, 1):
        de.append({"key": f"itens_b{B}", "value": str(len({r["item_id"] for r in items[B]}))})
        de.append({"key": f"lotes_b{B}", "value": str(len({r["batch_index"] for r in items[B]}))})
        de.append({"key": f"configs_b{B}", "value": str(len({r["config_id"] for r in items[B]}))})
        de.append({"key": f"pasadas_b{B}", "value": str(len({r["pass"] for r in items[B]}))})
    de.append(
        {
            "key": "remuestreos",
            "value": str(int(read(RES / "phase2-b32/differences.csv")[0]["n_resamples"])),
        }
    )
    de.append({"key": "calentamiento", "value": str(man["settings"]["warmup"])})
    de.append({"key": "medidos", "value": str(man["settings"]["repeats"])})
    de.append({"key": "rondas", "value": str(man["settings"]["rounds"])})
    de.append({"key": "estados_fidelidad", "value": str(man["settings"]["fidelity_max"])})
    compare_table("design.csv", de, ["key", "value"], ["key"])
    # the phase 1 forward CSVs of this folder (copied from checkpoint 1 traces) are not re-derived here
    NOTES.append(
        "data/forward_times.csv, row_slots.csv, merge_precision.csv, phase1_projection.csv are read as inputs (written by analyze_traces.py, merge_precision.py, phase1_projection.py; checked by their own scripts)."
    )


# ---------------------------------------------------------------- qualitative claims
def check_claims() -> None:
    sp = {(r["B"], r["variant"], r["policy"]): r for r in phase2_speed_rows()}

    def ratio(B, v, p):
        return float(sp[(B, v, p)]["ratio_same_mean"])

    claims = {
        "pesos fusionados con keep es más rápido que M0 con keep": ratio(
            "32", "pesos fusionados", "keep"
        )
        < 1,
        "pesos fusionados con compactación es más rápido que M0 con compactación": ratio(
            "32", "pesos fusionados", "compactación"
        )
        < 1,
        "PEFT fp32 con keep es más lento que M0": ratio("32", "PEFT fp32 (hoy)", "keep") > 1,
        "fusionado en el lugar con keep queda a la par de M0 (entre 0,95 y 1,0)": 0.95
        <= ratio("32", "fusionado en el lugar", "keep")
        <= 1.0,
        "a B = 1 pesos fusionados es más rápido y PEFT fp32 más lento": ratio(
            "1", "pesos fusionados", "keep"
        )
        < 1
        < ratio("1", "PEFT fp32 (hoy)", "keep"),
        "la compactación baja a la mitad el tiempo de M0 (razón < 0,5)": float(
            sp[("32", "M0", "compactación")]["ratio_today_mean"]
        )
        < 0.5,
    }
    for text, ok in claims.items():
        if not ok:
            fail(f"claim fails: {text}")
    NOTES.append(f"{len(claims)} qualitative claims asserted on the CSVs")


# ---------------------------------------------------------------- PDF text
WORD = re.compile(r"[^\s()\[\];,:·•«»\"']*[A-Za-zÁÉÍÓÚáéíóúñÑ_/\\\-.][^\s()\[\];:·•«»\"']*")
NUMBER = re.compile(r"(?<![\w.])[−+]?\d+(?:[.,]\d+)*(?![\w])")
STRUCT = {str(i) for i in range(0, 15)} | {
    "16",
    "32",
    "100",
    "95",
}  # section/figure/table numbers, batch sizes, 0, 100, IC level 95 %
SECTION = re.compile(r"^\d\.\d$")


def pdf_text() -> str:
    """Text of the pages without the running footer (the page number, a line of digits)."""
    from pypdf import PdfReader

    r = PdfReader(str(BP.PDF))
    out = []
    for p in r.pages:
        lines = (p.extract_text() or "").splitlines()
        lines = [ln for ln in lines if not re.fullmatch(r"\s*\d+\s*", ln)]  # running page numbers
        out.append(chr(10).join(re.sub(r"^\s*\d+\s+(?=Experimento 3)", "", ln) for ln in lines))
    return chr(10).join(out)


def check_pdf(reg: list[dict]) -> dict:
    text = pdf_text()
    flat = re.sub(r"\s+", "", text)
    missing = []
    for r in reg:
        if r["text"] and re.sub(r"\s+", "", r["text"]) not in flat:
            missing.append(r["text"])
    if missing:
        fail(f"registered texts missing from the PDF: {sorted(set(missing))[:20]}")
    # every number in the PDF text: strip words and dates, then find numbers
    body = re.sub(r"\d{4}-\d{2}-\d{2}", " ", text)
    body = WORD.sub(" ", body)
    registered = {re.sub(r"\s+", "", r["text"]) for r in reg if r["text"]}
    # a registered text such as "16:01 a 18:56 UTC" or "2 h 17 min" registers each of its numbers
    for r in reg:
        if r["text"]:
            registered |= set(NUMBER.findall(r["text"]))
    unknown = []
    found = 0
    for m in NUMBER.finditer(body):
        tok = m.group(0)
        found += 1
        if tok in registered or tok in STRUCT or SECTION.match(tok):
            continue
        unknown.append(tok)
    if unknown:
        fail(f"numbers in the PDF text that are not registered: {sorted(set(unknown))}")
    return {"numbers_in_text": found, "unregistered": sorted(set(unknown))}


def main() -> None:
    story = BP.build_story()
    reg = list(BP.REG)
    counts = check_registry(reg)
    check_derived()
    check_claims()
    pdf = check_pdf(reg)
    ses = [r for r in reg if r["type"] == "ses"]
    print("registered numbers by type:", counts)
    print(f"flowables in story: {len(story)}")
    print(f"PDF numbers found: {pdf['numbers_in_text']}")
    print(f"session facts not verifiable from files ({len(ses)}), printed with their source:")
    for r in sorted({(r["text"], r["source"]) for r in ses}):
        print(f"  - {r[0]}  [{r[1]}]")
    for n in NOTES:
        print("note:", n)
    if FAIL:
        print(f"\nFAILED: {len(FAIL)} problems")
        for f_ in FAIL:
            print("  -", f_)
        sys.exit(1)
    print(
        "\nOK: every registered number matches its source, every derived table matches its recomputation, every number in the PDF is registered or structural."
    )


if __name__ == "__main__":
    main()
