"""Score the benchmark. One-to-one matching: true event interval = envelope FWHM
[c - d/2, c + d/2]; detected event = supra-threshold region with onset/offset at the
Vinding level min(threshold, peak/2) (interpolated). Pairs are matched one-to-one by
maximal temporal overlap (Hungarian algorithm), pairs need overlap > 0.
Splitting: true event overlapped by >= 2 detections. Merging: detection overlapping >= 2 true events.
Threshold multiplier per method: the value maximising F1 on the mixed condition, then fixed for all conditions."""
import sys, numpy as np, pickle, pandas as pd
from scipy.optimize import linear_sum_assignment
import burst_detection_final as bd
sys.path.insert(0, '.'); from lib import FOI, TOI, FS
NJ = np.round(TOI * FS).astype(int) + 7; TF = NJ / FS; NA = bd.N_ANALYSIS
MIN = NA / 100 / 60
R = pickle.load(open('bench_v.pkl', 'rb'))
VALID = lambda d, m: m not in ('full', 'nolag') or d['iters'][m][1] < 500
conds = ['mixed', 'close', 'overlap', 'null_ap', 'null_nb', 'null_tr']


def series(d, method, sel):
    if method == 'bp':
        return d['bp']
    L, Fr, T = d[method]
    pk = FOI[Fr.argmax(0)]
    if sel == 'oracle':
        k = int(np.argmax([np.corrcoef(T[:, q], d['tp'])[0, 1] for q in range(3)]))
    else:
        cand = [q for q in range(3) if 13 <= pk[q] <= 30]
        if not cand:
            return None
        k = max(cand, key=lambda q: pk[q])
    return T[:, k]


def detect(z, mult):
    x = z[:NA]; thr = mult * np.median(x); s, e = bd.epochs(x, thr); out = []
    for a, b in zip(s, e):
        k = a + int(np.argmax(x[a:b])); lev = min(thr, x[k] / 2); l = k
        while l > 0 and z[l - 1] > lev: l -= 1
        r = k
        while r < len(z) - 1 and z[r + 1] > lev: r += 1
        xl = l - (z[l] - lev) / (z[l] - z[l - 1]) if l > 0 else float(l)
        xr = r + (z[r] - lev) / (z[r] - z[r + 1]) if r < len(z) - 1 else float(r)
        out.append((np.interp(xl, np.arange(len(TF)), TF), np.interp(xr, np.arange(len(TF)), TF)))
    return np.array(out).reshape(-1, 2)


def score(det, truth):
    tr = truth[(truth[:, 0] > TF[0]) & (truth[:, 0] < TF[NA - 1])] if len(truth) else truth
    T = np.c_[tr[:, 0] - tr[:, 1] / 2, tr[:, 0] + tr[:, 1] / 2] if len(tr) else np.zeros((0, 2))
    O = np.maximum(0, np.minimum(T[:, None, 1], det[None, :, 1]) - np.maximum(T[:, None, 0], det[None, :, 0])) \
        if len(T) and len(det) else np.zeros((len(T), len(det)))
    pairs = []
    if O.size:
        ri, ci = linear_sum_assignment(-O)
        pairs = [(i, k) for i, k in zip(ri, ci) if O[i, k] > 0]
    on = [det[k, 0] - T[i, 0] for i, k in pairs]; off = [det[k, 1] - T[i, 1] for i, k in pairs]
    dur = [(det[k, 1] - det[k, 0]) - (T[i, 1] - T[i, 0]) for i, k in pairs]
    split = int(((O > 0).sum(1) >= 2).sum()) if O.size else 0
    merge = int(((O > 0).sum(0) >= 2).sum()) if O.size else 0
    matched = set(i for i, k in pairs)
    return dict(nt=len(T), nd=len(det), tp=len(pairs), on=on, off=off, dur=dur, split=split, merge=merge,
                hit=np.array([i in matched for i in range(len(T))]), tr=tr)


variants = [('full', 'rule'), ('full', 'oracle'), ('nolag', 'rule'), ('nolag', 'oracle'),
            ('nmf', 'rule'), ('nmf', 'oracle'), ('bp', '-')]
GRID = np.round(np.arange(1.0, 11.0001, 0.1), 1)   # threshold multiples of the median
mults, f1curves = {}, {}
for m, s in variants:
    ids = [i for i in range(10) if VALID(R[('mixed', i)], m)]
    zs = [series(R[('mixed', i)], m, s) for i in ids]
    f1 = []
    for g in GRID:
        tp = nd = nt = 0
        for i, z in enumerate(zs):
            det = detect(z, g) if z is not None else np.zeros((0, 2))
            r = score(det, R[('mixed', ids[i])]['truth']); tp += r['tp']; nd += r['nd']; nt += r['nt']
        p = tp / nd if nd else 0; rc = tp / nt; f1.append(2 * p * rc / (p + rc) if p + rc else 0)
    f1curves[(m, s)] = np.array(f1); mults[(m, s)] = GRID[int(np.argmax(f1))]
    print(m, s, 'best F1 %.3f at %.1f x median' % (max(f1), mults[(m, s)]), flush=True)
rows, strata = [], []
for c in conds:
    seeds = sorted(i for (cc, i) in R if cc == c)
    for m, s in variants:
        if s == 'oracle' and c.startswith('null'):
            continue
        acc = dict(nt=0, nd=0, tp=0, on=[], off=[], dur=[], split=0, merge=0); nset = 0
        for i in seeds:
            if not VALID(R[(c, i)], m): continue
            z = series(R[(c, i)], m, s); nset += 1
            det = detect(z, mults[(m, s)]) if z is not None else np.zeros((0, 2))
            r = score(det, R[(c, i)]['truth'])
            for k in ('nt', 'nd', 'tp', 'split', 'merge'): acc[k] += r[k]
            for k in ('on', 'off', 'dur'): acc[k] += r[k]
            if c == 'mixed':
                for (cc, d, f, a), h in zip(r['tr'], r['hit']):
                    strata.append(dict(method=m, sel=s, freq=f, dur=d, amp=a, hit=h))
        q = lambda v: 1e3 * np.median(v) if len(v) else np.nan
        qa = lambda v: 1e3 * np.median(np.abs(v)) if len(v) else np.nan
        rows.append(dict(cond=c, method=m, sel=s, mult=mults[(m, s)],
                         precision=acc['tp'] / acc['nd'] if acc['nd'] else np.nan,
                         recall=acc['tp'] / acc['nt'] if acc['nt'] else np.nan,
                         false_per_min=(acc['nd'] - acc['tp']) / (nset * MIN) if nset else float('nan'),
                         onset_err=q(acc['on']), onset_abs=qa(acc['on']),
                         offset_err=q(acc['off']), offset_abs=qa(acc['off']),
                         dur_err=q(acc['dur']),
                         split=acc['split'] / acc['nt'] if acc['nt'] else np.nan,
                         merge=acc['merge'] / acc['nd'] if acc['nd'] else np.nan,
                         n_true=acc['nt'], n_det=acc['nd'], n_sets=nset, n_all=len(seeds)))
df = pd.DataFrame(rows); st = pd.DataFrame(strata)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(df.round(3).to_string(index=False))
st['durbin'] = pd.cut(st.dur, [0, .15, .3, .5], labels=['50-150', '150-300', '300-500'])
st['fbin'] = pd.cut(st.freq, [13, 18, 24, 30], labels=['13-18', '18-24', '24-30'])
for col in ('amp', 'durbin', 'fbin'):
    print('\nRecall by', col); print(st.groupby(['method', 'sel', col], observed=True).hit.mean().unstack().round(3))
df.to_csv('bench_results_v.csv', index=False); st.to_csv('bench_strata_v.csv', index=False)
pickle.dump(dict(df=df, st=st, mults=mults, f1=f1curves), open('bench_scored_v.pkl', 'wb'))
