"""Exploratory CPU analyses C1-C3 for the paper outline. Reads items.csv only; writes nothing."""
import csv, sys, collections
import numpy as np
csv.field_size_limit(10**9)
R = sys.argv[1]
def load(exp):
    with open(f"{R}/{exp}/items.csv", encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))
rows = []
for e in ['cp1-main-mgsm','cp1-main-ifeval','cp1-main-flores','cp3-dllm-mgsm','cp3-dllm-ifeval','cp4-dllm-mgsm','cp4-dllm-ifeval','cp4-dllm-flores','cp2-arms-mgsm','cp2-arms-ifeval']:
    try: rows += load(e)
    except FileNotFoundError: print('missing', e)
print('settings:', sorted(collections.Counter((r['benchmark'], r['setting']) for r in rows).items()))
print('final cols:', [c for c in rows[0].keys() if 'final' in c or 'mgsm' in c])
def fl(x):
    try: return float(x)
    except (TypeError, ValueError): return np.nan
# index: (benchmark, setting, lang) -> {pair: row}; keep first experiment that has the cell (cp3 PARD before cp4 replicate is identical)
idx = collections.defaultdict(dict)
for r in rows:
    idx[(r['benchmark'], r['setting'], r['lang'])].setdefault(r['pair'], r)
excl = set()
for (b, s, l), d in idx.items():
    if b == 'ifeval':
        for p, r in d.items():
            if str(r.get('ifeval_has_language_instr', '')).lower() in ('true', '1', '1.0'): excl.add(p)
print('ifeval pairs with a language instruction in either language:', len(excl))
rng = np.random.default_rng(0)
def boot(fn, pairs, n=10000):
    pairs = np.array(pairs); est = fn(pairs)
    reps = np.array([fn(pairs[rng.integers(0, len(pairs), len(pairs))]) for _ in range(n)])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5]); return est, lo, hi
def fmt(t): return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
def score(b, s, l):
    d = idx[(b, s, l)]; return lambda ps: np.nanmean([fl(d[p]['quality_primary']) for p in ps]) * 100
def common(b, cells):
    ps = None
    for s in cells:
        for l in ('es', 'en'):
            k = set(idx[(b, s, l)]); ps = k if ps is None else ps & k
    return sorted(ps)
print("\n== C1: score drop k1 -> k4, es minus en (pp; negative = Spanish falls more)")
for b in ('mgsm', 'ifeval'):
    ps = common(b, ['k1-b16', 'k4-b16'])
    f = lambda q, b=b: (score(b,'k4-b16','es')(q) - score(b,'k1-b16','es')(q)) - (score(b,'k4-b16','en')(q) - score(b,'k1-b16','en')(q))
    fe = lambda q, b=b: score(b,'k4-b16','es')(q) - score(b,'k1-b16','es')(q)
    fn_ = lambda q, b=b: score(b,'k4-b16','en')(q) - score(b,'k1-b16','en')(q)
    print(b, 'n', len(ps), 'es', fmt(boot(fe, ps)), 'en', fmt(boot(fn_, ps)), 'es-en', fmt(boot(f, ps)))
print("\n== C3: MGSM order x parallelism steps (pp), per language and es minus en")
K1, TH, L2R, PARD = 'k1-b16', 'tau0.9-b16', 'ptau1.0-b16', 'ptau0.9-b16'
names = {k for k in idx if k[0] == 'mgsm'}
TH = [s for (b, s, l) in names if s.startswith('tau') or s.startswith('thr')][0] if not any(s == TH for (b, s, l) in names) else TH
ps = common('mgsm', [K1, TH, L2R, PARD])
steps = {'parallelism under confidence (threshold - k1)': (TH, K1), 'parallelism at frontier (PARD - L2R)': (PARD, L2R),
         'order at one token (L2R - k1)': (L2R, K1), 'order at several (PARD - threshold)': (PARD, TH)}
for name, (a, c) in steps.items():
    out = []
    for l in ('es', 'en'):
        out.append(fmt(boot(lambda q, a=a, c=c, l=l: score('mgsm', a, l)(q) - score('mgsm', c, l)(q), ps)))
    did = fmt(boot(lambda q, a=a, c=c: (score('mgsm', a, 'es')(q) - score('mgsm', c, 'es')(q)) - (score('mgsm', a, 'en')(q) - score('mgsm', c, 'en')(q)), ps))
    print(f"{name}: n {len(ps)} es {out[0]} en {out[1]} es-en {did}")
def eff(kind, l):
    if kind == 'order': return lambda q: 0.5 * ((score('mgsm', PARD, l)(q) - score('mgsm', TH, l)(q)) + (score('mgsm', L2R, l)(q) - score('mgsm', K1, l)(q)))
    return lambda q: 0.5 * ((score('mgsm', TH, l)(q) - score('mgsm', K1, l)(q)) + (score('mgsm', PARD, l)(q) - score('mgsm', L2R, l)(q)))
for kind in ('order', 'parallelism'):
    print(kind, 'effect: es', fmt(boot(eff(kind, 'es'), ps)), 'en', fmt(boot(eff(kind, 'en'), ps)), 'es-en', fmt(boot(lambda q, kind=kind: eff(kind, 'es')(q) - eff(kind, 'en')(q), ps)))
print("\n== C2: word breaks (non_word + splice) per 100 words and per 100 multi-token words; pooled sums; IFEval exclusion")
def rate(b_list, s, l, per):
    def fn(q):
        num = den = 0.0
        for b in b_list:
            d = idx[(b, s, l)]
            for p in q:
                bb, pp = p.split('|', 1)
                if bb != b: continue
                r = d[pp]; num += fl(r['bw_non_word']) + fl(r['bw_splice']); den += fl(r[per])
        return 100 * num / den if den else np.nan
    return fn
for scope in (['mgsm'], ['mgsm', 'ifeval'], ['mgsm', 'ifeval', 'flores']):
    for s in ('k1-b16', 'k2-b16', 'k4-b16', TH):
        ps2 = []
        for b in scope:
            keys = set(idx[(b, s, 'es')]) & set(idx[(b, s, 'en')])
            if b == 'ifeval': keys -= excl
            ps2 += [f"{b}|{p}" for p in sorted(keys)]
        if not ps2: continue
        line = f"{'+'.join(scope)} {s} n {len(ps2)}:"
        for per, lab in (('bw_words', '/100 words'), ('bw_multi', '/100 multi-token words')):
            es = boot(rate(scope, s, 'es', per), ps2, 2000); en = boot(rate(scope, s, 'en', per), ps2, 2000)
            ratio = boot(lambda q, per=per: rate(scope, s, 'es', per)(q) / rate(scope, s, 'en', per)(q), ps2, 2000)
            line += f"  {lab}: es {es[0]:.2f} [{es[1]:.2f}, {es[2]:.2f}] en {en[0]:.2f} [{en[1]:.2f}, {en[2]:.2f}] ratio {ratio[0]:.1f} [{ratio[1]:.1f}, {ratio[2]:.1f}]"
        print(line)
    # share of multi-token words in the output
    for l in ('es', 'en'):
        m = w = 0.0
        for b in scope:
            for p, r in idx[(b, 'k1-b16', l)].items():
                if b == 'ifeval' and p in excl: continue
                m += fl(r['bw_multi']); w += fl(r['bw_words'])
        print(f"   share of multi-token words in k=1 outputs, {'+'.join(scope)} {l}: {100*m/w:.1f}%")
