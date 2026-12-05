# ruff: noqa: E501
"""Derived tables of the ft-es checkpoint 1 report. Run from the repository root (no GPU):

    uv run python reports/experiment_3_ft_es/checkpoint_1/derive.py

Reads the per-item rows (results/ft-es-c1-mgsm-{es,en}/items.csv), the local run directories
(runs/ft-es-c1-mgsm-es-*: only the batch forwards of each sample), the timing, D1 and D2b outputs of
the worker and the training logs (results/ft-es/training/runs/m{1,2}/log.jsonl). Writes
reports/experiment_3_ft_es/checkpoint_1/data/*.csv.

Before writing anything it recomputes, with the same code as scripts/ft_report.py
(dllm_planners.analysis.ft_es), the side-by-side tables of M0, M1 and M2 from items.csv and stops if
any value or interval differs from the report of record. Then:
- e7_marginal.csv: accuracy and tokens per forward of every E7 checkpoint with its own 95 % interval
  (the report of record gives only the paired differences against M0), plus the training tokens seen
  recomputed from each arm's log;
- e7_share.csv (Pr5), cross_lang.csv (Pr3, Pr4): exploratory ratios with a paired bootstrap over the
  200 items (the same MGSM pair ids in es and en), 10,000 resamples, seed 0, percentile interval;
- q2_discordant.csv: the MGSM-es items where exactly one of M1 and M2 is correct;
- timing_batches.csv, timing_models.csv: the timing job's seconds per batch next to the batch's
  forwards in the bench run (same frozen batches; that the timing decode repeated those forwards is
  an assumption: the timing tool records no forwards);
- d1_boot.csv, d2b_boot.csv: intervals for D1 and D2b (the tool wrote none), bootstrap over items
  (D1: the 200 MGSM-es items, paired across models; D2b: the validation examples), with the
  project's bootstrap (dllm_planners.analysis.contrasts), 10,000 resamples, seed 0;
- m0_fpw_item.csv: M0's forwards per word as a per-item mean, the aggregation of the Nemotron
  experiment's T2, for the reproducibility table;
- training_val.csv, training_epochs.csv: validation every 100 updates and the per-epoch train loss;
- lora_cost.csv, lora_cost_summary.csv: the M2 adapter's safetensors header (tensors, dtypes,
  shapes; artifacts/ft-es/m2/ckpt-p100/, gitignored, must be local) and an arithmetic estimate of
  the extra memory traffic of the unmerged fp32 LoRA layers per batch forward (a hypothesis, not
  profiled; byte model in `lora_bytes`);
- time_decomposition.csv: the time ratio to M0 split into seconds per batch forward x batch
  forwards, with the per-row batch forwards and NFE as alternatives.
Not reviewed by a human.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from dllm_planners.analysis import contrasts as C
from dllm_planners.analysis import ft_es as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "data"
W = ROOT / "results" / "ft-es" / "checkpoint-1"
REC = W / "tables" / "report-20261205T183436Z"
TRAIN = ROOT / "results" / "ft-es" / "training" / "runs"
N_RES, SEED = 10_000, 0
ARMS = ("M0", "M1", "M2")
MODEL_KEYS = {
    "M0": "nemotron-labs-diffusion-3b",
    "M1": "nemotron-labs-diffusion-3b-ft-m1",
    "M2": "nemotron-labs-diffusion-3b-ft-m2",
}
RUN_ES = {
    a: f"ft-es-c1-mgsm-es-{k}-ptau0.9-b32-s0" for a, k in MODEL_KEYS.items()
}  # bench run ids, MGSM-es


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with open(OUT / name, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {(OUT / name).relative_to(ROOT)} ({len(rows)} rows)")


def items(lang: str) -> list[dict]:
    rows = read_csv(ROOT / "results" / f"ft-es-c1-mgsm-{lang}" / "items.csv")
    for r in rows:
        r["truncated"] = {"true": True, "false": False}[r["truncated"]]
    return rows


def close(a, b, tol=1e-12) -> bool:
    if a in (None, "") or b in (None, ""):
        return a in (None, "") and b in (None, "")
    a, b = float(a), float(b)
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol


# ------------------------------------------------------------------ recompute the record
def check_record(es: list[dict], en: list[dict]) -> None:
    """Side by side of M0, M1, M2 from items.csv with ft_es, against the report of record (every
    metric that needs no run directory: all but batch_forwards)."""
    metrics = [m for m in F.MGSM_METRICS if m != "batch_forwards"]
    for lang, rows in (("es", es), ("en", en)):
        rec = {r["metric"]: r for r in read_csv(REC / f"mgsm-{lang}_side_by_side.csv")}
        for line in F.side_by_side(rows, list(ARMS), metrics):
            for k, v in line.items():
                if k == "metric":
                    continue
                if not close(v, rec[line["metric"]][k]):
                    raise SystemExit(
                        f"{lang} {line['metric']} {k}: {v} != {rec[line['metric']][k]}"
                    )
    print("recomputed side-by-side (es, en) equals the report of record")


# ------------------------------------------------------------------ E7
def e7(es: list[dict]) -> None:
    cells = ["M0"] + [f"{a}-p{p}" for a in ("M1", "M2") for p in (25, 50, 75)] + ["M1", "M2"]
    sbs = {line["metric"]: line for line in F.side_by_side(es, cells, ["accuracy", "tpf"])}
    rec = {r["metric"]: r for r in read_csv(REC / "mgsm-es_side_by_side.csv")}
    e7rec = read_csv(REC / "mgsm-es_e7.csv")
    out = []
    for cell in cells:
        arm, pct = (cell.split("-p")[0], int(cell.split("-p")[1])) if "-p" in cell else (cell, 100)
        if cell == "M0":
            pct = 0
        step = {0: 0, 25: 169, 50: 338, 75: 507, 100: 676}[pct]
        seen = 0
        if arm != "M0":
            seen = F.tokens_seen(TRAIN / arm.lower() / "log.jsonl", step)
            tool = next(int(r["tokens_seen"]) for r in e7rec if r["cell"] == cell)
            if seen != tool:
                raise SystemExit(f"tokens seen {cell}: log {seen} != tool {tool}")
        line = {"cell": cell, "arm": arm, "pct": pct, "step": step, "tokens_seen_log": seen}
        for m in ("accuracy", "tpf"):
            s = sbs[m]
            line[m], line[f"{m}_ci_lo"], line[f"{m}_ci_hi"] = (
                s[cell],
                s[f"{cell}_ci_lo"],
                s[f"{cell}_ci_hi"],
            )
            line[f"{m}_n"] = s[f"{cell}_n"]
            if cell in ARMS:  # must equal the record
                for suf in ("", "_ci_lo", "_ci_hi"):
                    if not close(s[f"{cell}{suf}"], rec[m][f"{cell}{suf}"]):
                        raise SystemExit(f"E7 {cell} {m}{suf} differs from the record")
        out.append(line)
    write_csv("e7_marginal.csv", out)

    # Pr5: share of the final tokens-per-forward gain over M0 reached at each checkpoint
    tpf = defaultdict(dict)
    for r in es:
        tpf[F.cell_label(r)][r["item_id"]] = float(r["tpf_content"])
    ids = sorted(tpf["M0"])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), size=(N_RES, len(ids)))
    share = []
    for arm in ("M1", "M2"):
        base = np.array([tpf["M0"][i] for i in ids])
        final = np.array([tpf[arm][i] for i in ids])
        for pct in (25, 50, 75):
            mid = np.array([tpf[f"{arm}-p{pct}"][i] for i in ids])
            est = (mid.mean() - base.mean()) / (final.mean() - base.mean())
            reps = (mid[idx].mean(1) - base[idx].mean(1)) / (final[idx].mean(1) - base[idx].mean(1))
            lo, hi = np.quantile(reps, [0.025, 0.975])
            share.append(
                {
                    "arm": arm,
                    "pct": pct,
                    "share": float(est),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                    "n_items": len(ids),
                    "n_resamples": N_RES,
                    "seed": SEED,
                }
            )
    write_csv("e7_share.csv", share)


# ------------------------------------------------------------------ Pr3 and Pr4 (es vs en)
def cross_lang(es: list[dict], en: list[dict]) -> None:
    def per(rows, cell, col):
        return {
            r["pair"]: (
                float(r[col]) if col != "fpw" else (float(r["nfe_gen"]), float(r["out_words"]))
            )
            for r in rows
            if F.cell_label(r) == cell
        }

    pairs = sorted(per(es, "M0", "tpf_content"))
    if pairs != sorted(per(en, "M0", "tpf_content")):
        raise SystemExit("MGSM es and en do not share the 200 pair ids")
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(pairs), size=(N_RES, len(pairs)))
    out = []

    def add(name, model, est, reps):
        lo, hi = np.quantile(reps, [0.025, 0.975])
        out.append(
            {
                "quantity": name,
                "model": model,
                "value": float(est),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "n_pairs": len(pairs),
                "n_resamples": N_RES,
                "seed": SEED,
            }
        )

    for m in ARMS:  # Pr3: es/en ratio of pooled forwards per word
        e = per(es, m, "fpw")
        n = per(en, m, "fpw")
        ne = np.array([e[p][0] for p in pairs])
        we = np.array([e[p][1] for p in pairs])
        nn = np.array([n[p][0] for p in pairs])
        wn = np.array([n[p][1] for p in pairs])
        est = (ne.sum() / we.sum()) / (nn.sum() / wn.sum())
        reps = (ne[idx].sum(1) / we[idx].sum(1)) / (nn[idx].sum(1) / wn[idx].sum(1))
        add("fpw_ratio_es_over_en", m, est, reps)
    for m in ("M1", "M2"):  # Pr4: relative tokens-per-forward gain over M0, es and en
        gains = {}
        for lang, rows in (("es", es), ("en", en)):
            a = per(rows, m, "tpf_content")
            b = per(rows, "M0", "tpf_content")
            av = np.array([a[p] for p in pairs])
            bv = np.array([b[p] for p in pairs])
            gains[lang] = (av.mean() / bv.mean() - 1, av[idx].mean(1) / bv[idx].mean(1) - 1)
            add(f"tpf_gain_{lang}", m, *gains[lang])
        add(
            "tpf_gain_es_minus_en",
            m,
            gains["es"][0] - gains["en"][0],
            gains["es"][1] - gains["en"][1],
        )
    write_csv("cross_lang.csv", out)


# ------------------------------------------------------------------ Q2 discordant items
def discordant(es: list[dict]) -> None:
    by = defaultdict(dict)
    for r in es:
        by[F.cell_label(r)][r["item_id"]] = r
    out = []
    for i in sorted(by["M1"]):
        a, b = by["M1"][i], by["M2"][i]
        ca, cb = float(a["mgsm_final_correct"]), float(b["mgsm_final_correct"])
        if ca == cb:
            continue
        out.append(
            {
                "item_id": i,
                "gold": a["gold_answer"],
                "m1_answer": a["mgsm_final_answer"],
                "m2_answer": b["mgsm_final_answer"],
                "correct": "M1" if ca > cb else "M2",
                "m1_cap": a["truncated"],
                "m2_cap": b["truncated"],
                "m1_tokens": int(a["n_content"]),
                "m2_tokens": int(b["n_content"]),
            }
        )
    q2 = read_csv(REC / "q2.csv")[0]
    n1 = sum(r["correct"] == "M1" for r in out)
    n2 = sum(r["correct"] == "M2" for r in out)
    if (n1, n2) != (int(q2["m1_only_correct"]), int(q2["m2_only_correct"])):
        raise SystemExit(f"discordant {n1}/{n2} != q2.csv")
    out.sort(key=lambda r: (r["correct"], r["item_id"]))
    write_csv("q2_discordant.csv", out)


# ------------------------------------------------------------------ timing
def timing(es: list[dict]) -> None:
    man = json.loads((W / "tables" / "timing" / "timing-manifest.json").read_text("utf-8"))
    rows = read_csv(W / "tables" / "timing" / "timing.csv")
    trunc = {(F.cell_label(r), r["item_id"]): r["truncated"] for r in es}
    label = {v: k for k, v in MODEL_KEYS.items()}
    per_batch, per_model = [], []
    for arm in ARMS:
        tot_s = tot_f = 0.0
        n_samples = 0
        for bi, batch in enumerate(man["batches"]):
            fwd, bidx, gen = set(), set(), []
            for item in batch:
                res = json.loads(
                    (ROOT / "runs" / RUN_ES[arm] / "samples" / item / "result.json").read_text(
                        "utf-8"
                    )
                )
                fwd.add(res["totals"]["batch"]["batch_fwd"])
                bidx.add(res["totals"]["batch"]["batch_index"])
                gen.append(int(res["totals"]["n_generated"]))
            if len(fwd) != 1 or bidx != {bi}:
                raise SystemExit(f"{arm} batch {bi}: bench batch {bidx} / forwards {fwd}")
            t = [r for r in rows if label[r["model"]] == arm and int(r["batch_index"]) == bi]
            if len(t) != 1 or int(t[0]["n_samples"]) != len(batch):
                raise SystemExit(f"{arm} batch {bi}: timing rows {t}")
            s, f = float(t[0]["elapsed_s"]), fwd.pop()
            per_batch.append(
                {
                    "model": arm,
                    "batch": bi,
                    "n_samples": len(batch),
                    "elapsed_s": s,
                    "batch_fwd": f,
                    "s_per_fwd": s / f,
                    "longest_row_tokens": max(gen),
                    "rows_at_cap": sum(trunc[(arm, i)] for i in batch),
                }
            )
            tot_s += s
            tot_f += f
            n_samples += len(batch)
        per_model.append(
            {
                "model": arm,
                "n_batches": len(man["batches"]),
                "n_samples": n_samples,
                "total_s": tot_s,
                "s_per_sample": tot_s / n_samples,
                "batch_fwd_total": int(tot_f),
                "s_per_fwd": tot_s / tot_f,
            }
        )
    base = per_model[0]
    for m in per_model:
        m["ratio_s_to_M0"] = m["total_s"] / base["total_s"]
        m["ratio_fwd_to_M0"] = m["batch_fwd_total"] / base["batch_fwd_total"]
        m["ratio_s_per_fwd_to_M0"] = m["s_per_fwd"] / base["s_per_fwd"]
    m1 = {r["batch"]: r["elapsed_s"] for r in per_batch if r["model"] == "M1"}
    m2 = {r["batch"]: r["elapsed_s"] for r in per_batch if r["model"] == "M2"}
    for m in per_model:
        m["batches_m2_slower_than_m1"] = sum(m2[b] > m1[b] for b in m1)
    write_csv("timing_batches.csv", per_batch)
    write_csv("timing_models.csv", per_model)


# ------------------------------------------------------------------ D1 and D2b intervals
def _boot_ratio(per_item: dict, cells: list, weights: dict) -> C.ContrastResult:
    crow = [
        {"item": i, "cell": c, "stats": per_item[c][i]} for c in cells for i in sorted(per_item[c])
    ]
    return C.bootstrap_contrast(
        crow, weights, C.pooled_ratio("ratio", name="ratio"), n_resamples=N_RES, seed=SEED
    )


def d1() -> None:
    label = {v: k for k, v in MODEL_KEYS.items()}
    summ = {label[r["model"]]: r for r in read_csv(W / "tables" / "d1" / "commits-summary.csv")}
    with gzip.open(W / "tables" / "d1" / "commits.csv.gz", "rt", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    # metric -> (value column, row filter, summary column)
    defs = {
        "commit_len": ("commit_len", None, "mean_commit_len"),
        "forced_leftmost": ("forced_leftmost", None, "forced_leftmost_rate"),
        "frontier_conf": ("frontier_conf", None, "mean_frontier_conf"),
        "ar_disagree": ("ar_disagree", None, "frac_disagree"),
        "ar_prefix": ("ar_prefix", None, "mean_ar_prefix"),
        "f1_ar_disagree": ("ar_disagree", True, "f1_frac_disagree"),
        "f1_ar_prefix": ("ar_prefix", True, "f1_mean_ar_prefix"),
        "later_ar_disagree": ("ar_disagree", False, "later_frac_disagree"),
        "later_ar_prefix": ("ar_prefix", False, "later_mean_ar_prefix"),
    }
    out = []
    for name, (col, f1, scol) in defs.items():
        per = {a: defaultdict(lambda: [0.0, 0.0]) for a in ARMS}
        for r in rows:
            if f1 is not None and (r["frontier"] == "1") != f1:
                continue
            s = per[label[r["model"]]][r["sample_id"]]
            s[0] += float(r[col])
            s[1] += 1.0
        per = {a: {i: tuple(v) for i, v in d.items()} for a, d in per.items()}
        for a in ARMS:
            res = _boot_ratio(per, [a], {a: 1.0})
            if not close(res.estimate, summ[a][scol], 1e-9):
                raise SystemExit(f"D1 {name} {a}: {res.estimate} != summary {summ[a][scol]}")
            out.append(
                {
                    "metric": name,
                    "row_kind": "model",
                    "model": a,
                    "value": res.estimate,
                    "ci_lo": res.ci_low,
                    "ci_hi": res.ci_high,
                    "n_commits": int(sum(v[1] for v in per[a].values())),
                    "n_items": len(per[a]),
                }
            )
        for x, y in F.DEFAULT_PAIRS:
            res = _boot_ratio(per, [x, y], C.difference(x, y))
            out.append(
                {
                    "metric": name,
                    "row_kind": "difference",
                    "model": f"{x} - {y}",
                    "value": res.estimate,
                    "ci_lo": res.ci_low,
                    "ci_hi": res.ci_high,
                    "n_commits": "",
                    "n_items": len(set(per[x]) & set(per[y])),
                }
            )
    write_csv("d1_boot.csv", out)


def d2b() -> None:
    summ = {r["source"]: r for r in read_csv(W / "tables" / "d2b" / "argmax-summary.csv")}
    per = {"all": defaultdict(lambda: [0.0, 0.0])}
    for r in read_csv(W / "tables" / "d2b" / "argmax.csv"):
        for cell in ("all", r["source"]):
            per.setdefault(cell, defaultdict(lambda: [0.0, 0.0]))
            s = per[cell][r["example_id"]]
            s[0] += float(r["n_disagree"])
            s[1] += float(r["n_masked"])
    per = {c: {i: tuple(v) for i, v in d.items()} for c, d in per.items()}
    out = []
    for cell in ("all", "bactrian-x", "gsm8k-es"):
        res = _boot_ratio(per, [cell], {cell: 1.0})
        if not close(res.estimate, summ[cell]["frac_disagree"], 1e-12):
            raise SystemExit(f"D2b {cell}: {res.estimate} != {summ[cell]['frac_disagree']}")
        out.append(
            {
                "source": cell,
                "frac_disagree": res.estimate,
                "ci_lo": res.ci_low,
                "ci_hi": res.ci_high,
                "n_examples": len(per[cell]),
                "n_masked": int(sum(v[1] for v in per[cell].values())),
                "n_disagree": int(sum(v[0] for v in per[cell].values())),
            }
        )
    write_csv("d2b_boot.csv", out)


# ------------------------------------------------------------------ M0 per-item forwards per word
def m0_fpw_item(es: list[dict], en: list[dict]) -> None:
    mdef = F.MetricDef(
        "fpw_item", lambda: C.mean_metric("ratio", name="fpw_item"), F._one("nfe_gen_per_word")
    )
    out = []
    for lang, rows in (("es", es), ("en", en)):
        b = F._boot(rows, {"M0": 1.0}, mdef, cell_key=F.cell_label, n_resamples=N_RES, seed=SEED)
        out.append(
            {
                "lang": lang,
                "model": "M0",
                "fpw_item_mean": b.result.estimate,
                "ci_lo": b.result.ci_low,
                "ci_hi": b.result.ci_high,
                "n": b.n_rows["M0"],
            }
        )
    write_csv("m0_fpw_item.csv", out)


# ------------------------------------------------------------------ training logs
EPOCHS = ((1, 1, 225), (2, 226, 450), (3, 451, 676))


def training() -> None:
    val, ep = [], []
    for arm in ("m1", "m2"):
        recs = [
            json.loads(line)
            for line in (TRAIN / arm / "log.jsonl").read_text("utf-8").splitlines()
            if line.strip()
        ]
        steps = [r["step"] for r in recs if r["kind"] == "train"]
        if sorted(steps) != list(range(1, 677)):
            raise SystemExit(f"{arm}: train steps are not 1..676 once each")
        for r in recs:
            if r["kind"] == "val":
                val.append(
                    {
                        "arm": arm.upper(),
                        "step": r["step"],
                        "val_fixed": r["val_fixed"],
                        "m2_native": r["m2_native"],
                        "active_len": r["active_len"],
                    }
                )
        train = [r for r in recs if r["kind"] == "train"]
        for e, lo, hi in EPOCHS:
            sel = [r for r in train if lo <= r["step"] <= hi]
            line = {"arm": arm.upper(), "epoch": e, "first_update": lo, "last_update": hi}
            for k in ("l_rand", "l_pard"):
                v = np.array([r[k] for r in sel if r.get(k) is not None], dtype=float)
                line[k] = float(v.mean()) if len(v) else ""
                line[f"{k}_se"] = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) else ""
                line[f"{k}_n"] = len(v)
            ep.append(line)
    write_csv("training_val.csv", val)
    write_csv("training_epochs.csv", ep)


# ------------------------------------------------------------------ why a forward costs more
ADAPTER = ROOT / "artifacts" / "ft-es" / "m2" / "ckpt-p100"
BLOCK, BATCH = 32, 32  # tokens of a block and rows of a batch (spec ft-es-c1-mgsm-es.yaml)
L4_GBS = 300.0  # L4 memory bandwidth, vault/10-research/investigations/2026-11-02-analytic-forward-cost.md


def lora_bytes(t: int, d_in: int, d_out: int, r: int) -> int:
    """Extra memory traffic (bytes) of one unmerged PEFT LoRA linear on t bf16 tokens, adapter in
    float32 (peft 0.22.0 tuners/lora/layer.py L1177-1218), one read or write per element and step:
    cast x bf16 -> fp32 (read 2, write 4 per input element); lora_A reads x (4) and writes t x r
    (4); lora_B reads t x r (4) and writes t x d_out (4); `* scaling` reads and writes it (8);
    `result +` reads the bf16 base output and the fp32 term and writes fp32 (2 + 4 + 4); the cast
    back to bf16 reads 4 and writes 2; plus one read of A and B (fp32). A hypothesis, not profiled."""
    per_token = 10 * d_in + 28 * d_out + 8 * r
    return t * per_token + 4 * r * (d_in + d_out)


def adapter_cost() -> None:
    raw = (ADAPTER / "adapter_model.safetensors").read_bytes()
    n = int.from_bytes(raw[:8], "little")
    head = json.loads(raw[8 : 8 + n])
    head.pop("__metadata__", None)
    shapes: dict[str, dict] = defaultdict(lambda: {"layers": set()})
    for k, v in head.items():
        parts = k.split(".")
        proj, ab, layer = parts[-3], parts[-2], int(parts[parts.index("layers") + 1])
        d = shapes[proj]
        d["layers"].add(layer)
        if ab == "lora_A":
            d["r"], d["d_in"] = v["shape"]
        else:
            d["d_out"], d["r_b"] = v["shape"]
        d.setdefault("dtypes", set()).add(v["dtype"])
    t = BATCH * BLOCK
    proj_rows = []
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        d = shapes[proj]
        if d["r"] != d["r_b"]:
            raise SystemExit(f"{proj}: rank mismatch")
        proj_rows.append(
            {
                "proj": proj,
                "mlp": proj in ("gate_proj", "up_proj", "down_proj"),
                "n_layers": len(d["layers"]),
                "d_in": d["d_in"],
                "d_out": d["d_out"],
                "r": d["r"],
                "dtype": "/".join(sorted(d["dtypes"])),
                "bytes_per_layer": lora_bytes(t, d["d_in"], d["d_out"], d["r"]),
                "lora_flops_per_token": 2 * d["r"] * (d["d_in"] + d["d_out"]),
                "base_flops_per_token": 2 * d["d_in"] * d["d_out"],
            }
        )
    write_csv("lora_cost.csv", proj_rows)
    n_layers = {p["n_layers"] for p in proj_rows}
    if len(n_layers) != 1:
        raise SystemExit("adapter: projections on different layer counts")
    layers = n_layers.pop()
    per_layer = sum(p["bytes_per_layer"] for p in proj_rows)
    cfg = json.loads((ADAPTER / "adapter_config.json").read_text("utf-8"))
    write_csv(
        "lora_cost_summary.csv",
        [
            {
                "n_tensors": len(head),
                "dtypes": "/".join(sorted({v["dtype"] for v in head.values()})),
                "n_params": sum(math.prod(v["shape"]) for v in head.values()),
                "n_lora_layers": len(proj_rows) * layers,
                "n_layers": layers,
                "r": cfg["r"],
                "lora_alpha": cfg["lora_alpha"],
                "tokens_per_forward": t,
                "bytes_per_layer": per_layer,
                "mlp_share": sum(p["bytes_per_layer"] for p in proj_rows if p["mlp"]) / per_layer,
                "bytes_per_forward": per_layer * layers,
                "l4_gbs": L4_GBS,
                "ms_estimate": per_layer * layers / (L4_GBS * 1e9) * 1000,
                "lora_flop_share": sum(p["lora_flops_per_token"] for p in proj_rows)
                / sum(p["base_flops_per_token"] for p in proj_rows),
                "merged_copy_gb": 2 * layers * sum(p["d_in"] * p["d_out"] for p in proj_rows) / 1e9,
            }
        ],
    )


def time_decomposition() -> None:
    """Time ratio to M0 = (seconds per batch forward ratio) x (batch forward ratio). With the sums of
    the 7 timing batches the product is the time ratio by construction; with the per-row mean of
    the batch forwards (the report of record's batch_forwards) or with the per-row NFE it is not."""
    tm = {r["model"]: r for r in read_csv(OUT / "timing_models.csv")}
    sb = {r["metric"]: r for r in read_csv(REC / "mgsm-es_side_by_side.csv")}
    out = []
    for arm in ("M1", "M2"):
        per_fwd = float(tm[arm]["ratio_s_per_fwd_to_M0"])
        fwd_sum = float(tm[arm]["ratio_fwd_to_M0"])
        fwd_row = float(sb["batch_forwards"][arm]) / float(sb["batch_forwards"]["M0"])
        nfe = float(sb["nfe"][arm]) / float(sb["nfe"]["M0"])
        out.append(
            {
                "model": arm,
                "ratio_time": float(tm[arm]["ratio_s_to_M0"]),
                "ratio_s_per_fwd": per_fwd,
                "ratio_fwd_sum": fwd_sum,
                "product_sum": per_fwd * fwd_sum,
                "ratio_fwd_row": fwd_row,
                "product_row": per_fwd * fwd_row,
                "ratio_nfe": nfe,
                "product_nfe": per_fwd * nfe,
                "extra_ms_per_fwd": 1000
                * (float(tm[arm]["s_per_fwd"]) - float(tm["M0"]["s_per_fwd"])),
            }
        )
    write_csv("time_decomposition.csv", out)


def main() -> None:
    es, en = items("es"), items("en")
    check_record(es, en)
    e7(es)
    cross_lang(es, en)
    discordant(es)
    timing(es)
    d1()
    d2b()
    m0_fpw_item(es, en)
    training()
    adapter_cost()
    time_decomposition()


if __name__ == "__main__":
    main()
