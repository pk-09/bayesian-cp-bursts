"""Real data: osl-dynamics TDE-HMM (group model of the 23 controls, best of 3 runs) vs the full method."""
import sys, os, numpy as np, pickle
H=os.path.dirname(os.path.abspath(__file__)); sys.argv = ['x', H+'/out/results']; exec(open(H+'/score_hmm.py').read().split("out = []; summary")[0])
A = pickle.load(open('realcmp_v.pkl', 'rb'))
OFFS = 0.975 + 14 / 256; T0, T1 = OFFS, OFFS + (NA - 1) / 100
b, RR = best('real'); R = RR[b]; k = bstate(R)
f = R['f']; m = R['psd'].mean(0)
print('best run', b, 'FE', [round(RR[r]['fe'], 4) for r in (1, 2, 3)], 'burst state', k)
print('state peak (>=3 Hz):', [float(f[f >= 3][m[q, f >= 3].argmax()]) for q in range(3)],
      ' beta-band power:', np.round(m[:, (f >= 13) & (f <= 30)].mean(1), 4))
print('burst-state beta peak per control (13-30 Hz): median', np.median([f[(f >= 13) & (f <= 30)][R['psd'][i, k, (f >= 13) & (f <= 30)].argmax()] for i in range(23)]))
# run agreement: map each run's burst state, correlate probabilities
ks = {r: bstate(RR[r]) for r in (1, 2, 3)}
cr = [np.median([np.corrcoef(RR[u]['alp'][i][:, ks[u]], RR[v]['alp'][i][:, ks[v]])[0, 1] for i in range(23)]) for u, v in ((1, 2), (1, 3), (2, 3))]
print('run agreement of burst-state probability (median over controls) per pair:', np.round(cr, 3))
rate = []; life = []; fo = []; f1 = []; rec = []; prec = []; rz = []
for i in range(23):
    a = R['alp'][i]; ev = events(a, k, T0, T1)
    rate.append(len(ev) / (NA / 100 / 60)); life.append(1e3 * np.mean(ev[:, 1] - ev[:, 0]))
    fo.append(np.mean(a.argmax(1) == k))
    on_full = A['full']['rows'][i]['on'] / 100 + OFFS
    if len(ev) and len(on_full):
        dh = np.abs(ev[:, 0][:, None] - on_full[None, :]).min(1); df = np.abs(on_full[:, None] - ev[:, 0][None, :]).min(1)
        p = np.mean(dh <= 0.05); r = np.mean(df <= 0.05); prec.append(p); rec.append(r); f1.append(2 * p * r / (p + r) if p + r else 0)
    # correlation with the full-method beta activation
    tz = np.arange(len(A['full']['fac'][i])) / 100 + OFFS; ta = (np.arange(len(a)) + OFF) / 100
    rz.append(np.corrcoef(A['full']['fac'][i], np.interp(tz, ta, a[:, k]))[0, 1])
q = lambda v: f'{np.mean(v):.1f} +- {np.std(v, ddof=1):.1f} (median {np.median(v):.1f})'
print('HMM burst rate /min', q(rate), '| full method 40.4 +- 13.4')
print('HMM mean lifetime ms', q(life)); print('HMM fractional occupancy of burst state', q(100 * np.array(fo)), '%')
print('full-method onsets found by HMM (+-50 ms): median %.2f; HMM onsets found by full: median %.2f; F1 median %.2f (range %.2f-%.2f)' % (np.median(rec), np.median(prec), np.median(f1), min(f1), max(f1)))
print('corr(HMM burst-state probability, full-method beta activation): median %.2f (range %.2f-%.2f)' % (np.median(rz), min(rz), max(rz)))
print('across-control corr of rates HMM vs full: %.2f' % np.corrcoef(rate, [len(r['on']) / (NA / 100 / 60) for r in A['full']['rows']])[0, 1])
