"""Exploratory C2: word breaks per 100 words and per 100 multi-token words, es vs en. Reads items.csv only."""
import csv, sys, collections
import numpy as np
csv.field_size_limit(10**9)
R = sys.argv[1]
rows = []
for e in ['cp1-main-mgsm', 'cp1-main-ifeval', 'cp1-main-flores', 'cp4-dllm-mgsm', 'cp4-dllm-ifeval', 'cp4-dllm-flores', 'cp3-dllm-ifeval']:
    with open(f"{R}/{e}/items.csv", encoding='utf-8', newline='') as f:
        rows += list(csv.DictReader(f))
idx = collections.defaultdict(dict)
for r in rows:
    idx[(r['benchmark'], r['setting'], r['lang'])].setdefault(r['pair'], r)
excl = {p for (b, s, l), d in idx.items() if b == 'ifeval' for p, r in d.items() if str(r.get('ifeval_has_language_instr', '')).lower() in ('true', '1', '1.0')}
rng = np.random.default_rng(0)
def arrays(scope, s):
    out = {l: [] for l in ('es', 'en')}; strata = []
    for b in scope:
        keys = sorted(set(idx[(b, s, 'es')]) & set(idx[(b, s, 'en')]) - (excl if b == 'ifeval' else set()))
        for l in ('es', 'en'):
            d = idx[(b, s, l)]
            out[l] += [(float(d[p]['bw_non_word']) + float(d[p]['bw_splice']), float(d[p]['bw_words']), float(d[p]['bw_multi'])) for p in keys]
        strata += [b] * len(keys)
    return {l: np.array(v) for l, v in out.items()}, np.array(strata)
def stat(a, col):
    den = a[:, col].sum()
    return 100 * a[:, 0].sum() / den if den else np.nan
for scope in (['mgsm'], ['mgsm', 'ifeval'], ['mgsm', 'ifeval', 'flores']):
    for s in ('k1-b16', 'k2-b16', 'k4-b16', 'tau0.9-b16', 'ptau1.0-b16', 'ptau0.9-b16'):
        A, strata = arrays(scope, s)
        n = len(strata)
        if n == 0: continue
        groups = [np.where(strata == b)[0] for b in scope]
        reps = {k: [] for k in ('es_w', 'en_w', 'es_m', 'en_m', 'r_w', 'r_m')}
        for _ in range(4000):
            ii = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
            ew, nw = stat(A['es'][ii], 1), stat(A['en'][ii], 1); em, nm = stat(A['es'][ii], 2), stat(A['en'][ii], 2)
            reps['es_w'].append(ew); reps['en_w'].append(nw); reps['es_m'].append(em); reps['en_m'].append(nm)
            reps['r_w'].append(ew / nw if nw else np.nan); reps['r_m'].append(em / nm if nm else np.nan)
        ci = lambda k: "[%.2f, %.2f]" % tuple(np.nanpercentile(reps[k], [2.5, 97.5]))
        ew, nw, em, nm = stat(A['es'], 1), stat(A['en'], 1), stat(A['es'], 2), stat(A['en'], 2)
        share = lambda l: 100 * A[l][:, 2].sum() / A[l][:, 1].sum()
        print(f"{'+'.join(scope):18s} {s:12s} n={n:5d} | /100 words: es {ew:.2f} {ci('es_w')} en {nw:.2f} {ci('en_w')} ratio {ew/nw if nw else float('nan'):.1f} {ci('r_w')} | /100 multi-token words: es {em:.2f} {ci('es_m')} en {nm:.2f} {ci('en_m')} ratio {em/nm if nm else float('nan'):.1f} {ci('r_m')} | multi share es {share('es'):.1f}% en {share('en'):.1f}%")
