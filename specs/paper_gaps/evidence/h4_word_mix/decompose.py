# ruff: noqa
"""Word-mix decomposition of the es-en gap (k4) and of the k1->k4 rise, with a paired item bootstrap."""

import json, sys
import numpy as np
from dllm_planners.metrics.broken_words_v2 import EXCLUDED

B = 4  # buckets 1,2,3,4+


def load(path):
    cnt = {}  # (lang, pair) -> array [B,2] words, wb
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if r["kind"] != "word" or r["skip"] in EXCLUDED:
            continue
        lang, pair = r["lang"], r["sample_id"].split("-")[2]
        a = cnt.setdefault((lang, pair), np.zeros((B, 2)))
        b = min(int(r["n_tokens"]), 4) - 1
        a[b, 0] += 1
        a[b, 1] += 1 if (r["broken"] and r["subtype"] in ("non_word", "splice")) else 0
    return cnt


def arr(cnt, pairs, lang):
    return np.stack([cnt.get((lang, p), np.zeros((B, 2))) for p in pairs])  # (n, B, 2)


def stats(lo_es, lo_en, hi_es, hi_en, merge34=False):
    def prep(x):
        s = x.sum(0)
        if merge34:
            s = np.vstack([s[:2], s[2:].sum(0, keepdims=True)])
        w, b = s[:, 0], s[:, 1]
        return w / w.sum(), np.divide(b, w, out=np.zeros_like(b), where=w > 0) * 100

    (s_eh, r_eh), (s_nh, r_nh) = prep(hi_es), prep(hi_en)
    (s_el, r_el), (s_nl, r_nl) = prep(lo_es), prep(lo_en)
    R = lambda s, r: float(s @ r)
    gap = R(s_eh, r_eh) - R(s_nh, r_nh)
    comp_gap = [R(s_eh - s_nh, r_nh) / gap, R(s_eh - s_nh, r_eh) / gap]  # en-rate ref, es-rate ref
    d_es = R(s_eh, r_eh) - R(s_el, r_el)
    d_en = R(s_nh, r_nh) - R(s_nl, r_nl)
    D = d_es - d_en
    cf_es = R(s_eh, r_nh) - R(s_el, r_nl)  # es word mix, en rates
    cf_en = R(s_nh, r_eh) - R(s_nl, r_el)  # en word mix, es rates
    comp_rise = [(cf_es - d_en) / D, (d_es - cf_en) / D]
    return gap, comp_gap, D, comp_rise


lo, hi, name = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
pairs = sorted({p for (_, p) in hi} & {p for (_, p) in lo})
X = [arr(lo, pairs, "es"), arr(lo, pairs, "en"), arr(hi, pairs, "es"), arr(hi, pairs, "en")]
for merge in (False, True):
    g, cg, D, cr = stats(*X, merge34=merge)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(pairs), len(pairs))
        bs.append(stats(*[x[i] for x in X], merge34=merge))
    q = lambda vals: np.percentile(vals, [2.5, 97.5]).round(2).tolist()
    print(f"{name} merge34={merge} pairs={len(pairs)}")
    print(
        f"  k4 gap es-en {g:.2f}; word-mix share: en-rate ref {cg[0]:.2f} {q([b[1][0] for b in bs])}, es-rate ref {cg[1]:.2f} {q([b[1][1] for b in bs])}"
    )
    print(
        f"  rise diff {D:.2f}; word-mix share: en-rate ref {cr[0]:.2f} {q([b[3][0] for b in bs])}, es-rate ref {cr[1]:.2f} {q([b[3][1] for b in bs])}"
    )
