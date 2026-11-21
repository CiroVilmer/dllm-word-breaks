"""Audit of checkpoint 4 (issue #27): independent recomputation from the stored per-item rows.

Exploratory, not reviewed by a human. CPU only. Run from the repo root:

    uv run python results/planner-vs-model/audit_recompute.py [RESULTS_DIR] \
        > results/planner-vs-model/audit_recompute.txt

Reads <RESULTS_DIR>/<exp>/items.csv (default `results`; gitignored, see `existing_data.py`).
It does not import the project's analysis code: its bootstrap is written here, so that it is a
second implementation of the numbers in `existing_data.txt`.

Sections:
1. Per cell: content tokens, output words, tokens per forward, share of items at the cap.
2. Spot checks of `existing_data.txt` (paired percentile bootstrap over pairs, 10,000, seed 0).
3. How often k = 1 and threshold 0.9 give the same output. Proxy: equal chrF++ statistics and
   equal `n_content` on FLORES+ (an upper bound on the token-identical share); on MGSM and
   IFEval, the share of items whose correctness differs.
4. The es - en interaction on the additive scale (pp) and on the log-odds scale.
5. Power of a two-sided 5% paired test for margins of 2, 3 and 5 pp, from the paired SDs of
   the stored contrasts.
"""

from __future__ import annotations

import csv
import math
import sys
from statistics import NormalDist

import numpy as np

csv.field_size_limit(10**9)
B = 10_000
SEED = 0
LANGS = ("es", "en")
CELLS = {
    "mgsm": {
        "k1": ("cp1-main-mgsm", "k1-b16"),
        "tau": ("cp1-main-mgsm", "tau0.9-b16"),
        "pard": ("cp3-dllm-mgsm", "ptau0.9-b16"),
        "ar": ("cp3-ar-mgsm", "ar-gen-b16"),
    },
    "ifeval": {
        "k1": ("cp1-main-ifeval", "k1-b16"),
        "tau": ("cp1-main-ifeval", "tau0.9-b16"),
        "pard": ("cp3-dllm-ifeval", "ptau0.9-b16"),
        "ar": ("cp3-ar-ifeval", "ar-gen-b16"),
    },
    "flores": {
        "k1": ("cp1-main-flores", "k1-b16"),
        "tau": ("cp1-main-flores", "tau0.9-b16"),
        "ar": ("cp3-ar-flores", "ar-gen-b16"),
    },
}

_cache: dict[str, list[dict]] = {}


def load(results_dir: str, exp: str) -> list[dict]:
    if exp not in _cache:
        with open(f"{results_dir}/{exp}/items.csv", encoding="utf-8") as f:
            _cache[exp] = list(csv.DictReader(f))
    return _cache[exp]


def cell(results_dir: str, bench: str, role: str) -> dict[tuple[str, str], dict]:
    exp, setting = CELLS[bench][role]
    rows = load(results_dir, exp)
    picked = [r for r in rows if r["setting"] == setting and r["lang"] in LANGS]
    return {(r["pair"], r["lang"]): r for r in picked}


def num(value: str | None) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def acc(c: dict, pair: str, lang: str) -> float:
    return 100.0 * float(c[(pair, lang)]["quality_primary"])


def boot(d) -> tuple[float, tuple[float, float], float]:
    d = np.asarray(d, dtype=float)
    idx = np.random.default_rng(SEED).integers(0, len(d), size=(B, len(d)))
    reps = d[idx].mean(axis=1)
    lo, hi = np.quantile(reps, [0.025, 0.975])
    return float(d.mean()), (float(lo), float(hi)), float(reps.std(ddof=1))


def common_pairs(ca: dict, cb: dict) -> list[str]:
    pairs = sorted({p for p, _ in ca} & {p for p, _ in cb})
    return [p for p in pairs if all((p, lang) in ca and (p, lang) in cb for lang in LANGS)]


def section_cells(rd: str) -> None:
    print("== 1. Per cell: length, tokens per forward, share at the cap ==")
    for bench, roles in CELLS.items():
        for role in roles:
            c = cell(rd, bench, role)
            for lang in LANGS:
                rs = [r for (_, lg), r in c.items() if lg == lang]
                tokens = sum(num(r["n_content"]) or 0 for r in rs)
                fwds = sum(num(r["n_content_fwds"]) or 0 for r in rs)
                words = [num(r["out_words"]) for r in rs if num(r["out_words"]) is not None]
                cap = sum(1 for r in rs if r["truncated"].lower() == "true") / len(rs)
                print(
                    f"  {bench:7s} {role:5s} {lang} n={len(rs):4d} "
                    f"content tokens={tokens / len(rs):6.1f} words={sum(words) / len(words):6.1f} "
                    f"tokens per forward={tokens / fwds if fwds else math.nan:5.2f} "
                    f"at cap={cap:.3f}"
                )


def section_spot_checks(rd: str) -> None:
    print("\n== 2. Spot checks of existing_data.txt (accuracy, pp) ==")
    checks = [
        ("mgsm", "pard", "tau"),
        ("mgsm", "k1", "tau"),
        ("mgsm", "pard", "k1"),
        ("ifeval", "k1", "tau"),
        ("ifeval", "pard", "k1"),
    ]
    for bench, a, b in checks:
        ca, cb = cell(rd, bench, a), cell(rd, bench, b)
        pairs = common_pairs(ca, cb)
        des = [acc(ca, p, "es") - acc(cb, p, "es") for p in pairs]
        den = [acc(ca, p, "en") - acc(cb, p, "en") for p in pairs]
        did = [x - y for x, y in zip(des, den, strict=True)]
        for name, d in (("es", des), ("en", den), ("DiD", did)):
            est, (lo, hi), se = boot(d)
            print(
                f"  {bench} {a}-{b} {name:3s} n={len(d)} est={est:+6.2f} "
                f"CI95=[{lo:+.2f}, {hi:+.2f}] se={se:.2f} sd={np.std(d, ddof=1):.1f}"
            )


def section_same_output(rd: str) -> None:
    print("\n== 3. k = 1 vs threshold 0.9: how often the output is the same ==")
    ck, ct = cell(rd, "flores", "k1"), cell(rd, "flores", "tau")
    for lang in LANGS:
        keys = [k for k in ck if k[1] == lang and k in ct]
        same = sum(
            1
            for k in keys
            if ck[k]["chrf_stats"] == ct[k]["chrf_stats"]
            and ck[k]["n_content"] == ct[k]["n_content"]
        )
        d = np.array([num(ck[k]["chrf_sentence"]) - num(ct[k]["chrf_sentence"]) for k in keys])
        nz = d[d != 0]
        print(
            f"  flores {lang}: n={len(keys)} same chrF++ stats and length={same} "
            f"({same / len(keys):.1%}); sentence chrF++ difference mean={d.mean():+.3f} "
            f"sd={d.std(ddof=1):.2f}; non-zero n={len(nz)} mean={nz.mean():+.2f}"
        )
    for bench in ("mgsm", "ifeval"):
        ck, ct = cell(rd, bench, "k1"), cell(rd, bench, "tau")
        for lang in LANGS:
            keys = [k for k in ck if k[1] == lang and k in ct]
            flips = np.mean([acc(ck, k[0], lang) != acc(ct, k[0], lang) for k in keys])
            print(f"  {bench} {lang}: items whose correctness differs={flips:.1%}")


def section_scale(rd: str) -> None:
    print("\n== 4. es - en interaction: additive (pp) vs log-odds ==")
    for bench in ("mgsm", "ifeval"):
        for a, b in (("pard", "tau"), ("k1", "tau"), ("pard", "k1"), ("ar", "pard"), ("ar", "k1")):
            ca, cb = cell(rd, bench, a), cell(rd, bench, b)
            pairs = common_pairs(ca, cb)
            m = (
                np.array(
                    [
                        [acc(ca, p, "es"), acc(cb, p, "es"), acc(ca, p, "en"), acc(cb, p, "en")]
                        for p in pairs
                    ]
                )
                / 100.0
            )
            idx = np.random.default_rng(SEED).integers(0, len(m), size=(B, len(m)))
            means = np.clip(m[idx].mean(axis=1), 1e-6, 1 - 1e-6)
            full = m.mean(axis=0)
            add = 100 * ((full[0] - full[1]) - (full[2] - full[3]))
            logit = np.log(full / (1 - full))
            lodds = (logit[0] - logit[1]) - (logit[2] - logit[3])
            rl = np.log(means / (1 - means))
            reps_l = (rl[:, 0] - rl[:, 1]) - (rl[:, 2] - rl[:, 3])
            reps_a = 100 * ((means[:, 0] - means[:, 1]) - (means[:, 2] - means[:, 3]))
            print(
                f"  {bench} {a}-{b}: additive {add:+6.2f} pp "
                f"[{np.quantile(reps_a, 0.025):+.1f}, {np.quantile(reps_a, 0.975):+.1f}] | "
                f"log-odds {lodds:+.3f} "
                f"[{np.quantile(reps_l, 0.025):+.2f}, {np.quantile(reps_l, 0.975):+.2f}]"
            )


def section_power() -> None:
    print("\n== 5. Power of a two-sided 5% paired test, by true margin ==")
    nd = NormalDist()
    z = nd.inv_cdf(0.975)
    mde = z + nd.inv_cdf(0.80)

    def power(delta: float, se: float) -> float:
        return 1 - nd.cdf(z - delta / se) + nd.cdf(-z - delta / se)

    # Paired SDs: the smallest and largest of the stored contrasts (section 2 and
    # existing_data.txt): k1 - tau (same checkpoint) and PARD - k1 (two checkpoints).
    cases = [
        ("MGSM Q1 es, sd 45.5", 45.5, 200),
        ("MGSM Q1 es, sd 52.0", 52.0, 200),
        ("MGSM Q2, sd 54.0", 54.0, 200),
        ("MGSM Q2, sd 65.0", 65.0, 200),
        ("IFEval Q1 es, sd 31.0", 31.0, 491),
        ("IFEval Q1 es, sd 43.0", 43.0, 491),
        ("IFEval Q2, sd 41.0", 41.0, 491),
        ("IFEval Q2, sd 60.0", 60.0, 491),
    ]
    for name, sd, n in cases:
        se = sd / math.sqrt(n)
        print(
            f"  {name:22s} se={se:5.2f} power at 2 pp={power(2, se):.2f} 3 pp={power(3, se):.2f} "
            f"5 pp={power(5, se):.2f} | detectable with 80%={mde * se:5.2f} pp | "
            f"pairs for 80% at 2 pp={math.ceil((mde * sd / 2) ** 2)}"
        )


def main() -> None:
    rd = sys.argv[1] if len(sys.argv) > 1 else "results"
    section_cells(rd)
    section_spot_checks(rd)
    section_same_output(rd)
    section_scale(rd)
    section_power()


if __name__ == "__main__":
    main()
