"""Issue #27 (planner vs model): what the existing per-item rows already say. CPU only.

Exploratory, not reviewed by a human. Run from the repo root:

    uv run python results/planner-vs-model/existing_data.py \
        > results/planner-vs-model/existing_data.txt

Reads results/<exp>/items.csv (gitignored; rebuild with `bench.py rows`, or download from the HF
dataset named in README "Datos crudos del experimento 1"). Paired over `pair` (the same item in
es and en), so per-language contrasts and the es-en difference-in-differences (DiD) draw the
same items. Percentile bootstrap over pairs, 10,000 resamples, numpy default_rng(0); MGSM +
IFEval pooled rows resample within each benchmark. FLORES+ uses the MEAN SENTENCE chrF++ here
(exploration), not the corpus chrF++ of the reports.

Cells (Fast-dLLM v2 7B, batch 16, unless noted): co1/co2/co4/co8 = top-k co-reveal k = 1, 2, 4, 8
(confidence order inside the active sub-block); tau = threshold 0.9; pard = threshold-prefix
0.9 (checkpoint 3, another VM and code version than checkpoint 1); ar = Qwen2.5-7B-Instruct
(HF generate, greedy, batch 16).
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from statistics import NormalDist

import numpy as np

B = 10_000
SEED = 0

CELLS = {
    "mgsm": {
        "co1": ("cp1-main-mgsm", "k1-b16"),
        "co2": ("cp1-main-mgsm", "k2-b16"),
        "co4": ("cp1-main-mgsm", "k4-b16"),
        "co8": ("cp1-main-mgsm", "k8-b16"),
        "tau": ("cp1-main-mgsm", "tau0.9-b16"),
        "pard": ("cp3-dllm-mgsm", "ptau0.9-b16"),
        "ar": ("cp3-ar-mgsm", "ar-gen-b16"),
    },
    "ifeval": {
        "co1": ("cp1-main-ifeval", "k1-b16"),
        "co2": ("cp1-main-ifeval", "k2-b16"),
        "co4": ("cp1-main-ifeval", "k4-b16"),
        "co8": ("cp1-main-ifeval", "k8-b16"),
        "tau": ("cp1-main-ifeval", "tau0.9-b16"),
        "pard": ("cp3-dllm-ifeval", "ptau0.9-b16"),
        "ar": ("cp3-ar-ifeval", "ar-gen-b16"),
    },
    "flores": {
        "co1": ("cp1-main-flores", "k1-b16"),
        "co2": ("cp1-main-flores", "k2-b16"),
        "co4": ("cp1-main-flores", "k4-b16"),
        "co8": ("cp1-main-flores", "k8-b16"),
        "tau": ("cp1-main-flores", "tau0.9-b16"),
        "ar": ("cp3-ar-flores", "ar-gen-b16"),
    },
}

CONTRASTS = [
    ("pard", "tau"),
    ("pard", "co1"),
    ("co1", "tau"),
    ("co2", "co1"),
    ("co4", "co1"),
    ("ar", "co1"),
    ("ar", "pard"),
    ("ar", "tau"),
]

_rows: dict[str, list[dict]] = {}


def rows(exp: str) -> list[dict]:
    if exp not in _rows:
        with open(f"results/{exp}/items.csv", encoding="utf-8") as f:
            _rows[exp] = list(csv.DictReader(f))
    return _rows[exp]


def outcome(bench: str, r: dict) -> float:
    return float(r["chrf_sentence"]) if bench == "flores" else 100.0 * float(r["quality_primary"])


def load(bench: str) -> dict[str, dict[str, dict[str, float]]]:
    """cell -> lang -> pair -> outcome (pp for 0/1 scores, chrF++ points for FLORES+)."""
    out = {}
    for cell, (exp, setting) in CELLS[bench].items():
        d: dict[str, dict[str, float]] = defaultdict(dict)
        for r in rows(exp):
            if r["setting"] == setting:
                d[r["lang"]][r["pair"]] = outcome(bench, r)
        out[cell] = d
    return out


def common(data, a, b) -> list[str]:
    return sorted(set(data[a]["es"]) & set(data[b]["es"]) & set(data[a]["en"]) & set(data[b]["en"]))


def diffs(data, a, b):
    ps = common(data, a, b)
    es = np.array([data[a]["es"][p] - data[b]["es"][p] for p in ps])
    en = np.array([data[a]["en"][p] - data[b]["en"][p] for p in ps])
    return es, en


def boot(parts: list[np.ndarray], rng) -> tuple[float, float, float, float]:
    """Pooled mean over all items; resampled within each part (stratum)."""
    n = sum(len(x) for x in parts)
    reps = np.zeros(B)
    for x in parts:
        reps += x[rng.integers(0, len(x), size=(B, len(x)))].sum(axis=1)
    reps /= n
    est = sum(float(x.sum()) for x in parts) / n
    return (
        est,
        float(np.percentile(reps, 2.5)),
        float(np.percentile(reps, 97.5)),
        float(reps.std(ddof=1)),
    )


def mcnemar(es_or_en: np.ndarray) -> tuple[int, int, float]:
    b = int((es_or_en > 0).sum())
    c = int((es_or_en < 0).sum())
    n, k = b + c, min(b, c)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return b, c, p


def fmt(t) -> str:
    return f"{t[0]:+6.2f} [{t[1]:+6.2f}, {t[2]:+6.2f}] se={t[3]:4.2f}"


def per_benchmark(datas) -> None:
    for bench, data in datas.items():
        unit = "chrF++ (mean sentence)" if bench == "flores" else "pp"
        print(f"\n== {bench}, {unit} ==")
        for cell in data:
            ps = sorted(set(data[cell]["es"]) & set(data[cell]["en"]))
            es = np.mean([data[cell]["es"][p] for p in ps])
            en = np.mean([data[cell]["en"][p] for p in ps])
            print(f"  {cell:5s} n={len(ps):4d}  es={es:6.2f}  en={en:6.2f}  en-es={en - es:+6.2f}")
        for a, b in CONTRASTS:
            if a not in data or b not in data:
                continue
            es, en = diffs(data, a, b)
            rng = np.random.default_rng(SEED)
            r_es, r_en, r_did = boot([es], rng), boot([en], rng), boot([es - en], rng)
            sd_es, sd_en, sd_did = (v.std(ddof=1) for v in (es, en, es - en))
            print(
                f"  {a:>4s}-{b:<4s} n={len(es)}  es {fmt(r_es)} sd={sd_es:5.1f} | "
                f"en {fmt(r_en)} sd={sd_en:5.1f} | DiD {fmt(r_did)} sd={sd_did:5.1f}"
            )
            if bench != "flores":
                print(f"  {'':10s} McNemar (b, c, p): es {mcnemar(es)}  en {mcnemar(en)}")


def pooled(datas) -> None:
    print("\n== MGSM + IFEval pooled (691 pairs), pp, resampled within benchmark ==")
    for a, b in CONTRASTS:
        parts = [diffs(datas[k], a, b) for k in ("mgsm", "ifeval")]
        rng = np.random.default_rng(SEED)
        r_es = boot([p[0] for p in parts], rng)
        r_en = boot([p[1] for p in parts], rng)
        r_did = boot([p[0] - p[1] for p in parts], rng)
        print(f"  {a:>4s}-{b:<4s} es {fmt(r_es)} | en {fmt(r_en)} | DiD {fmt(r_did)}")


def noise_floor() -> None:
    """Same planner, same items, batch 1 vs batch 16 (checkpoint 0 pilot items, MGSM)."""
    print("\n== Noise floor: MGSM pilot items, batch 1 (cp0-batch1) vs batch 16 (cp0-pilot) ==")
    b1, b16 = rows("cp0-batch1-mgsm"), rows("cp0-pilot-mgsm")
    for k in ("k1", "k4"):
        x = {
            (r["lang"], r["pair"]): float(r["quality_primary"])
            for r in b1
            if r["setting"] == f"{k}-b1"
        }
        y = {
            (r["lang"], r["pair"]): float(r["quality_primary"])
            for r in b16
            if r["setting"] == f"{k}-b16" and r["batch_size"] == "16"
        }
        for lang in ("es", "en"):
            ks = [t for t in x if t in y and t[0] == lang]
            flips = sum(1 for t in ks if x[t] != y[t])
            a1 = 100 * np.mean([x[t] for t in ks])
            a16 = 100 * np.mean([y[t] for t in ks])
            share = 100 * flips / len(ks)
            print(
                f"  co-reveal {k} {lang}: n={len(ks)}  correctness flips {flips} ({share:.1f}%)"
                f"  acc b1={a1:.1f} b16={a16:.1f}"
            )


def sde_table() -> None:
    """Smallest detectable effect, SDE = (z_{1-alpha/(2m)} + z_0.80) * SD / sqrt(n), as spec-final
    §2 (power section). SDs are proxies taken from the existing contrasts printed above."""
    z = NormalDist().inv_cdf
    print("\n== SDE for a new contrast L2R1 vs PARD (SD proxies from existing contrasts) ==")
    for name, sd, n in [
        ("MGSM es", 52, 200),
        ("MGSM en", 37, 200),
        ("MGSM DiD", 65, 200),
        ("IFEval es", 43, 491),
        ("IFEval en", 39, 491),
        ("IFEval DiD", 60, 491),
        ("FLORES+ per language, SD 3", 3, 962),
        ("FLORES+ per language, SD 14", 14, 962),
        ("FLORES+ DiD, SD 3.5", 3.5, 962),
        ("FLORES+ DiD, SD 19.6", 19.6, 962),
    ]:
        s1 = (z(0.975) + z(0.8)) * sd / math.sqrt(n)
        s3 = (z(1 - 0.05 / 6) + z(0.8)) * sd / math.sqrt(n)
        print(f"  {name:28s} SD={sd:5.1f} n={n:4d}  SDE m=1 {s1:5.2f}  Holm m=3 {s3:5.2f}")
    for name, (s_m, s_i) in [
        ("pooled es", (52, 43)),
        ("pooled en", (37, 39)),
        ("pooled DiD", (65, 60)),
    ]:
        se = math.sqrt(200 * s_m**2 + 491 * s_i**2) / 691
        print(f"  MGSM + IFEval {name:14s} se={se:4.2f}  SDE m=1 {(z(0.975) + z(0.8)) * se:5.2f}")
    print("  Power of a two-sided 5% test for #27's predicted MGSM DiD (n = 200):")
    for sd in (50, 55, 65):
        se = sd / math.sqrt(200)
        pw = [NormalDist().cdf(d / se - z(0.975)) for d in (5, 6, 7)]
        print(f"    SD {sd}: DiD 5 -> {pw[0]:.2f}, 6 -> {pw[1]:.2f}, 7 -> {pw[2]:.2f}")


def same_run_proxy() -> None:
    """SEs and SDEs from the same-run pair k = 1 vs threshold tau 0.9 (checkpoint 1, one VM and
    one code version): a one-token-per-step decoder against an adaptive one, the closest analogue
    of L2R vs PARD in the stored data (reviewer's suggestion, 2026-11-18). Uses the project's own
    bootstrap (`analysis/contrasts.py`): accuracy as a mean, FLORES+ as corpus chrF++ recomputed
    per resample, word breaks as (non_word + splice) per 100 words pooled, IFEval with the
    response-language exclusion for word breaks (as in the reports)."""
    import json

    from dllm_planners.analysis import contrasts as C
    from dllm_planners.analysis.table37 import exclude_response_language

    z = NormalDist().inv_cdf
    k = z(0.975) + z(0.8)
    q1 = {("co1", "es"): 1.0, ("tau", "es"): -1.0}
    q2 = {("co1", "es"): 1.0, ("tau", "es"): -1.0, ("co1", "en"): -1.0, ("tau", "en"): 1.0}
    exp = {"mgsm": "cp1-main-mgsm", "ifeval": "cp1-main-ifeval", "flores": "cp1-main-flores"}
    setting = {"co1": "k1-b16", "tau": "tau0.9-b16"}

    def cell_rows(bench: str) -> list[dict]:
        keep = {v: c for c, v in setting.items()}
        return [r for r in rows(exp[bench]) if r["setting"] in keep]

    def item_rows(rs: list[dict], what: str) -> list:
        keep = {v: c for c, v in setting.items()}
        out = []
        for r in rs:
            cell = (keep[r["setting"]], r["lang"])
            if what == "score":
                stats = (float(r["quality_primary"]),)
            elif what == "chrf":
                stats = tuple(float(v) for v in json.loads(r["chrf_stats"]))
            else:
                stats = (float(r["bw_non_word"]) + float(r["bw_splice"]), float(r["bw_words"]))
            out.append(C.ItemRow(item=r["pair"], cell=cell, stats=stats))
        return out

    print("\n== Same-run proxy for L2R vs PARD: k = 1 minus tau 0.9 (checkpoint 1) ==")
    print("   estimate [CI95], SE, SDE (80% power, two-sided 5%, m = 1)")
    jobs = [
        ("MGSM score (pp)", "mgsm", "score", C.mean_metric("accuracy", scale=100.0)),
        ("IFEval score (pp)", "ifeval", "score", C.mean_metric("accuracy", scale=100.0)),
        ("FLORES+ corpus chrF++", "flores", "chrf", C.chrf_metric()),
        ("MGSM word breaks /100", "mgsm", "wb", C.broken_words_per_100()),
        ("IFEval word breaks /100 (excl.)", "ifeval", "wb", C.broken_words_per_100()),
        ("FLORES+ word breaks /100", "flores", "wb", C.broken_words_per_100()),
    ]
    for name, bench, what, metric in jobs:
        rs = cell_rows(bench)
        if bench == "ifeval" and what == "wb":
            # the helper expects typed rows; the raw CSV holds the flag as "true" / "false"
            typed = [
                dict(r, ifeval_has_language_instr=r["ifeval_has_language_instr"] == "true")
                for r in rs
            ]
            rs, excluded = exclude_response_language(typed)
            print(f"  (IFEval word breaks: {len({e['pair'] for e in excluded})} pairs excluded)")
        items = item_rows(rs, what)
        for qname, w in (("Q1 es", q1), ("Q2 es-en", q2)):
            res = C.bootstrap_contrast(items, w, metric)
            print(
                f"  {name:32s} {qname:8s} {res.estimate:+7.3f} [{res.ci_low:+7.3f}, "
                f"{res.ci_high:+7.3f}]  se={res.se:6.3f}  SDE={k * res.se:6.3f}  "
                f"n={min(res.n_items.values())}"
            )
    acc = [(b, it) for b in ("mgsm", "ifeval") for it in item_rows(cell_rows(b), "score")]
    strata = {it.item: b for b, it in acc}
    items = [it for _, it in acc]
    for qname, w in (("Q1 es", q1), ("Q2 es-en", q2)):
        res = C.bootstrap_contrast(items, w, C.mean_metric("accuracy", scale=100.0), strata=strata)
        print(
            f"  {'MGSM + IFEval pooled score (pp)':32s} {qname:8s} {res.estimate:+7.3f} "
            f"[{res.ci_low:+7.3f}, {res.ci_high:+7.3f}]  se={res.se:6.3f}  SDE={k * res.se:6.3f}"
        )


def main() -> None:
    datas = {b: load(b) for b in CELLS}
    per_benchmark(datas)
    pooled(datas)
    noise_floor()
    sde_table()
    same_run_proxy()


if __name__ == "__main__":
    main()
