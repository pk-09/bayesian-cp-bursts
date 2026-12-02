"""Real data, TDE-HMM with K = 3, 4, 6, 8 states (group model, best of 3 runs by free energy).
Burst state chosen by (abs) highest mean 13-30 Hz power, or (rel) highest 13-30 Hz power relative to the state's total 3-40 Hz power."""
import sys, os, numpy as np, pickle
H = os.path.dirname(os.path.abspath(__file__))
sys.argv = ['x', H + '/out/results']; exec(open(H + '/score_hmm.py').read().split("out = []; summary")[0])
A = pickle.load(open('realcmp_v.pkl', 'rb')); OFFS = 0.975 + 14 / 256; T0, T1 = OFFS, OFFS + (NA - 1) / 100
full_rate = np.array([len(r['on']) / (NA / 100 / 60) for r in A['full']['rows']])
def load(K, r):
    global RES
    RES = H + ('/out/results' if K == 3 else f'/out/results_K{K}'); return run('real', r)
def pick(R, how):
    f = R['f']; m = R['psd'].mean(0); b = (f >= 13) & (f <= 30); tot = (f >= 3) & (f <= 40)
    v = m[:, b].mean(1) if how == 'abs' else m[:, b].mean(1) / m[:, tot].mean(1)
    return int(np.argmax(v))
for K in (3, 4, 6, 8):
    RR = {r: load(K, r) for r in (1, 2, 3)}; b = min(RR, key=lambda r: RR[r]['fe']); R = RR[b]; f = R['f']; m = R['psd'].mean(0)
    pk = [float(f[(f >= 3) & (f <= 40)][m[q, (f >= 3) & (f <= 40)].argmax()]) for q in range(K)]
    bpk = [float(f[(f >= 13) & (f <= 30)][m[q, (f >= 13) & (f <= 30)].argmax()]) for q in range(K)]
    rel = m[:, (f >= 13) & (f <= 30)].mean(1) / m[:, (f >= 3) & (f <= 40)].mean(1)
    # does any state have a local spectral maximum inside 13-30 Hz?
    loc = []
    for q in range(K):
        y = m[q]; idx = [i for i in range(1, len(f) - 1) if 13 <= f[i] <= 30 and y[i] > y[i - 1] and y[i] > y[i + 1]]
        loc.append(float(f[idx[np.argmax(y[idx])]]) if idx else None)
    print(f'\n=== K={K}: best run {b}, FE {[round(RR[r]["fe"], 4) for r in (1, 2, 3)]}')
    print(' state peak 3-40 Hz:', pk); print(' local beta maximum:', loc); print(' rel. beta power:', np.round(rel, 2))
    for how in ('abs', 'rel'):
        k = pick(R, how); ks = {r: pick(RR[r], how) for r in (1, 2, 3)}
        cr = [np.median([np.corrcoef(RR[u]['alp'][i][:, ks[u]], RR[v]['alp'][i][:, ks[v]])[0, 1] for i in range(23)]) for u, v in ((1, 2), (1, 3), (2, 3))]
        rate = []; life = []; f1 = []; rz = []
        for i in range(23):
            a = R['alp'][i]; ev = events(a, k, T0, T1); rate.append(len(ev) / (NA / 100 / 60)); life.append(1e3 * np.mean(ev[:, 1] - ev[:, 0]) if len(ev) else np.nan)
            on = A['full']['rows'][i]['on'] / 100 + OFFS
            if len(ev) and len(on):
                p = np.mean(np.abs(ev[:, 0][:, None] - on[None, :]).min(1) <= 0.05); rr = np.mean(np.abs(on[:, None] - ev[:, 0][None, :]).min(1) <= 0.05)
                f1.append(2 * p * rr / (p + rr) if p + rr else 0)
            tz = np.arange(len(A['full']['fac'][i])) / 100 + OFFS; ta = (np.arange(len(a)) + OFF) / 100
            rz.append(np.corrcoef(A['full']['fac'][i], np.interp(tz, ta, a[:, k]))[0, 1])
        print(f' [{how}] burst state {k} (peak {pk[k]} Hz, beta max {bpk[k]} Hz, local beta max {loc[k]}): run agreement {np.round(cr, 2)}; '
              f'rate {np.mean(rate):.1f}+-{np.std(rate, ddof=1):.1f}/min (r with full {np.corrcoef(rate, full_rate)[0, 1]:.2f}); lifetime {np.nanmean(life):.0f} ms; '
              f'onset F1 with full median {np.median(f1):.2f}; corr with full beta activation median {np.median(rz):.2f} (max {np.max(rz):.2f})')
