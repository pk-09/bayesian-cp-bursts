"""Benchmark re-scored with the 'all beta components' option: events are detected in every
component whose spectrum peaks within 13-30 Hz (each at mult x its own median) and overlapping
events are merged. Same matching, scoring and threshold calibration (max F1, mixed condition) as bench_an.py."""
import sys, numpy as np, pickle, pandas as pd
sys.argv = ['x']; exec(open('bench_an.py').read().split("variants = ")[0])

GRID = np.round(np.arange(1.0, 11.0001, 0.1), 1)

def comps(d, method):
    L, Fr, T = d[method]; pk = FOI[Fr.argmax(0)]
    return [T[:, q] for q in range(3) if 13 <= pk[q] <= 30]

def detect_all(d, method, mult):
    ev = [e for z in comps(d, method) for e in detect(z, mult)]
    ev = sorted(map(tuple, ev)); out = []
    for a, b in ev:
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return np.array(out).reshape(-1, 2)

def run(method, mult, c):
    seeds = sorted(i for (cc, i) in R if cc == c)
    acc = dict(nt=0, nd=0, tp=0, on=[], off=[], dur=[], split=0, merge=0); hits = []; ncomp = []
    for i in seeds:
        d = R[(c, i)]; ncomp.append(len(comps(d, method)))
        r = score(detect_all(d, method, mult), d['truth'])
        for k in ('nt', 'nd', 'tp', 'split', 'merge'): acc[k] += r[k]
        for k in ('on', 'off', 'dur'): acc[k] += r[k]
        if c == 'mixed':
            for (cc, du, f, a), h in zip(r['tr'], r['hit']): hits.append(dict(freq=f, dur=du, amp=a, hit=h))
    return acc, len(seeds), hits, ncomp

out = []; strata = {}
for m in ['full', 'nolag', 'nmf']:
    f1 = []
    for g in GRID:
        acc, *_ = run(m, g, 'mixed'); p = acc['tp'] / acc['nd'] if acc['nd'] else 0; rc = acc['tp'] / acc['nt']
        f1.append(2 * p * rc / (p + rc) if p + rc else 0)
    g = GRID[int(np.argmax(f1))]; print(f'{m} all-beta: best F1 {max(f1):.3f} at {g:.1f} x median', flush=True)
    for c in conds:
        acc, n, hits, ncomp = run(m, g, c)
        q = lambda v: 1e3 * np.median(v) if len(v) else np.nan
        qa = lambda v: 1e3 * np.median(np.abs(v)) if len(v) else np.nan
        out.append(dict(cond=c, method=m, sel='all', mult=g,
                        precision=acc['tp'] / acc['nd'] if acc['nd'] else np.nan, recall=acc['tp'] / acc['nt'] if acc['nt'] else np.nan,
                        false_per_min=(acc['nd'] - acc['tp']) / (n * MIN), onset_abs=qa(acc['on']), offset_abs=qa(acc['off']),
                        dur_err=q(acc['dur']), split=acc['split'] / acc['nt'] if acc['nt'] else np.nan,
                        merge=acc['merge'] / acc['nd'] if acc['nd'] else np.nan, n_true=acc['nt'], n_det=acc['nd'],
                        beta_comps=np.mean(ncomp), f1=(2*acc['tp']/(acc['nd']+acc['nt']) if acc['nt'] else np.nan)))
        if c == 'mixed': strata[m] = pd.DataFrame(hits)
    # null conditions at 4.1 x median too
    for c in ['null_ap', 'null_nb', 'null_tr']:
        acc, n, _, _ = run(m, 4.1, c); print(f'   {m} all-beta {c} at 4.1x median: {acc["nd"]/(n*MIN):.1f} events/min')
df = pd.DataFrame(out); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(df.round(3).to_string(index=False))
for m, st in strata.items():
    st['fbin'] = pd.cut(st.freq, [13, 18, 24, 30], labels=['13-18', '18-24', '24-30'])
    st['durbin'] = pd.cut(st.dur, [0, .15, .3, .5], labels=['50-150', '150-300', '300-500'])
    print(m, 'recall by freq', st.groupby('fbin', observed=True).hit.mean().round(3).to_dict(),
          '| by amp', st.groupby('amp').hit.mean().round(3).to_dict(), '| by dur', st.groupby('durbin', observed=True).hit.mean().round(3).to_dict())
df.to_csv('bench_all_results.csv', index=False)
