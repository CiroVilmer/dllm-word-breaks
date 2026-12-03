"""S1 probe analysis (CPU, on fs-l4): what a generation cap of 960 instead of 512 costs (S2, S3).

1. Probe outcome: how many of the pilot's capped answers finish under 960, and how long they are.
2. Cost model of one optimizer update, fitted on every measured update of the day (pilot runs and
   the probe's long-only run): wall = a + b * computed, computed = sum over micro-batches of
   rows x (widest prompt + target blocks x 32), rebuilt from each update's example ids (checked
   against the logged `tokens_padded`).
3. S3 projection by simulation (the trainer's packing: consecutive groups of 4 in a random
   order): full train set sized with the pilot's (and probe's) per-source retention.
4. S2 projection: seconds per decode step at B = 32 from the pilot and probe batch times, times
   the expected longest answer of a batch of 32.
Labels: inputs measured; projections are [hypothesis].
"""

import json
import math
import random
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from dllm_planners.training import filter as F  # noqa: E402

BLOCK, MB, EB, EPOCHS, VAL_EVERY, VAL_MAX = 32, 4, 32, 3, 100, 256
FULL_TRAIN = {"gsm8k-es": 6255, "bactrian-x": 4753}  # prompts-v1 counts, train split
PILOT_TRAIN_PROMPTS = {"gsm8k-es": 682, "bactrian-x": 518}
A, L = Path("artifacts/ft-es"), Path.home() / "ftes-logs"
D = Path("datasets/ft-es")
out: dict = {}


def load(p):
    return {e.id: e for e in F.read_train(Path(p))}


pilot = load(D / "train-pilot-v1.jsonl")
probe = load(D / "probe960/train-probe960.jsonl")
pval = load(D / "val-pilot-v1.jsonl")
allx = {**pilot, **probe}

# ---- 1. probe outcome
man = json.load(open(D / "probe960/filter-probe960.manifest.json"))
out["probe_filter"] = man["counts"]["by_source"]
tl = sorted(len(e.target_ids) for e in probe.values())
out["probe_recovered_target_len"] = {
    "n": len(tl),
    "mean": st.mean(tl) if tl else None,
    "median": st.median(tl) if tl else None,
    "p90": tl[int(0.9 * (len(tl) - 1))] if tl else None,
    "max": max(tl) if tl else None,
}


# ---- 2. cost model
def mb_cost(exs):
    width = max(len(e.prompt_ids) for e in exs)
    nb = max(-(-len(e.target_ids) // BLOCK) for e in exs)
    computed = len(exs) * (width + nb * BLOCK)
    keep = sum(len(e.prompt_ids) + nb * BLOCK for e in exs)
    return computed, keep


def update_cost(ids):
    exs = [allx[i] for i in ids]
    c = k = 0
    for j in range(0, len(exs), MB):
        cc, kk = mb_cost(exs[j : j + MB])
        c, k = c + cc, k + kk
    return c, k


X, Y, check = [], [], []
runs = ["smoke-m1-mb4", "smoke-m2-mb4", "lr-m1-1e-4", "lr-m1-5e-5", "lr-m2-5e-5", "probe960-m1-mb4"]
per_run = {}
for r in runs:
    p = A / r / "log.jsonl"
    if not p.exists():
        continue
    recs = [json.loads(x) for x in open(p)]
    tr = [x for x in recs if x["kind"] == "train"]
    for x in tr:
        if not all(i in allx for i in x["example_ids"]):
            continue
        c, k = update_cost(x["example_ids"])
        check.append(k == x["tokens_padded"])
        X.append(c)
        Y.append(x["tokens"] / x["tokens_per_s"])
    per_run[r] = {
        "updates": len(tr),
        "wall_median_s": st.median(x["tokens"] / x["tokens_per_s"] for x in tr),
        "peak_gib": max(x["peak_mem_gib"] for x in tr),
        "tokens_mean": st.mean(x["tokens"] for x in tr),
        "tokens_padded_mean": st.mean(x["tokens_padded"] for x in tr),
    }
    # validation + load overhead per run: elapsed at the end minus the update walls
    if tr:
        per_run[r]["overhead_s"] = tr[-1]["elapsed_s"] - sum(
            x["tokens"] / x["tokens_per_s"] for x in tr
        )
out["runs"] = per_run
out["padded_model_matches_log"] = f"{sum(check)}/{len(check)}"
Xa, Ya = np.array(X, float), np.array(Y, float)
b, a = np.polyfit(Xa, Ya, 1)
res = Ya - (a + b * Xa)
out["cost_model"] = {
    "n_updates": len(X),
    "a_s": float(a),
    "b_s_per_1k_computed": float(b * 1000),
    "resid_sd_s": float(res.std()),
    "computed_range": [float(Xa.min()), float(Xa.max())],
}
# validation cost: per val example, from the pilot LR runs (2 validations of 61 examples each);
# overhead also holds the model load and checkpoint saves, so this is an upper bound
ov = [per_run[r]["overhead_s"] for r in ("lr-m1-5e-5", "lr-m2-5e-5") if r in per_run]
val_cost_per_ex = st.mean(ov) / (2 * len(pval)) if ov else 0.5
out["val_cost_per_example_s_upper"] = val_cost_per_ex


# ---- 3. S3 projection
def pools(with_probe):
    pl = {"gsm8k-es": [], "bactrian-x": []}
    for e in pilot.values():
        pl[e.source].append(e)
    if with_probe:
        for e in probe.values():
            pl[e.source].append(e)
    return pl


def simulate(with_probe, seed):
    pl = pools(with_probe)
    rng = random.Random(seed)
    pop = []
    for src, n_prompts in FULL_TRAIN.items():
        n = round(n_prompts * len(pl[src]) / PILOT_TRAIN_PROMPTS[src])
        pop += [rng.choice(pl[src]) for _ in range(n)]
    n = len(pop)
    h = math.ceil(EPOCHS * n / EB)
    stream = []
    while len(stream) < h * EB:
        perm = pop[:]
        rng.shuffle(perm)
        stream += perm
    total = 0.0
    for u in range(h):
        exs = stream[u * EB : (u + 1) * EB]
        c = sum(mb_cost(exs[j : j + MB])[0] for j in range(0, EB, MB))
        total += a + b * c
    real_tokens = sum(len(e.prompt_ids) + len(e.target_ids) for e in pop)
    n_val = h // VAL_EVERY + 2
    mean_len = st.mean(len(e.prompt_ids) + len(e.target_ids) for e in pop)
    pilot_len = st.mean(len(e.prompt_ids) + len(e.target_ids) for e in pilot.values())
    val_s = n_val * VAL_MAX * val_cost_per_ex * (mean_len / pilot_len)
    return {
        "n_train": n,
        "H": h,
        "train_h": total / 3600,
        "val_h": val_s / 3600,
        "real_tokens_per_epoch_M": real_tokens / 1e6,
    }


for name, wp in (("cap512", False), ("cap960", True)):
    sims = [simulate(wp, s) for s in range(10)]
    agg = {k: st.mean(s[k] for s in sims) for k in sims[0]}
    agg["per_arm_h"] = agg["train_h"] + agg["val_h"]
    agg["both_arms_h"] = 2 * agg["per_arm_h"]
    agg["train_h_range"] = [min(s["train_h"] for s in sims), max(s["train_h"] for s in sims)]
    out[f"s3_{name}"] = agg


# ---- 4. S2 projection
def batch_times(log):
    t = [
        float(m.group(1))
        for m in re.finditer(r"batch \d+: \d+ written, ([\d.]+) s", Path(log).read_text())
    ]
    return t


pt, qt = batch_times(L / "gen-pilot.log"), batch_times(L / "probe-gen.log")
out["gen_batches"] = {
    "pilot_n": len(pt),
    "pilot_mean_s": st.mean(pt),
    "probe_n": len(qt),
    "probe_mean_s": st.mean(qt) if qt else None,
    "probe_times": qt,
}


def out_len(run, cap):
    """Effective decode length per sample: first EOS + 1, else the cap."""
    lens = {}
    for p in sorted(Path(run, "samples").glob("*/result.json")):
        r = json.loads(p.read_text())
        gen = [int(i) for i in r["output_ids"]]  # generated ids only, cut after the first stop
        k = next((i for i, t in enumerate(gen) if t == F.EOS_ID), None)
        lens[p.parent.name] = (k + 1) if k is not None else cap
    return lens


try:
    l512 = out_len("runs/ft-es-gen-pilot-nemotron-labs-diffusion-3b-ar-ar-b32-s0", 512)
    l960 = out_len("runs/ft-es-probe-960-nemotron-labs-diffusion-3b-ar-ar-b32-s0", 960)
    out["len_check"] = {
        "pilot_n": len(l512),
        "pilot_at_cap": sum(v == 512 for v in l512.values()),
        "probe_n": len(l960),
        "probe_at_cap": sum(v == 960 for v in l960.values()),
    }
    merged = [l960.get(k, v) if v == 512 else v for k, v in l512.items()]
    s_step_512 = st.mean(pt) / 512  # nearly every pilot batch held a capped row
    # probe batches: the share of rows still at the cap says whether each batch ran to 960
    frac_cap = sum(v == 960 for v in l960.values()) / max(1, len(l960))
    out["probe_p_batch_reaches_960"] = 1 - (1 - frac_cap) ** 32
    s_step_960 = st.mean(qt) / 960 if qt else s_step_512
    rng = random.Random(0)
    n_items = 11587
    n_batches = math.ceil(n_items / 32)
    est = {}
    for name, pool, _cap in (("cap512", list(l512.values()), 512), ("cap960", merged, 960)):
        tot = 0.0
        for _ in range(n_batches):
            mx = max(rng.choice(pool) for _ in range(32))
            tot += mx * (s_step_512 if mx <= 512 else s_step_960)
        est[name] = tot / 3600
    out["s2_hours"] = est
    out["s_per_step"] = {"512": s_step_512, "960": s_step_960}
except Exception as err:  # the result.json layout may differ; report and go on
    out["s2_error"] = f"{type(err).__name__}: {err}"

print(json.dumps(out, indent=1, default=str))
(L / "probe-analysis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
