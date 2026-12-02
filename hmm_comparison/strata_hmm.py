import sys, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['x', H + '/out/results']; exec(open(H + '/score_hmm.py').read().split("out = []; summary")[0])
b, RR = best('mixed'); R = RR[b]; k = bstate(R); tr = []; hit = []
for i, nm in enumerate(R['files']):
    e = BENCH[('mixed', int(nm.split('_')[-1].split('.')[0]))]; r = score(events(R['alp'][i], k, TF[0], TF[NA - 1]), e['truth'])
    tr.append(r['tr']); hit.append(r['hit'])
tr = np.vstack(tr); hit = np.concatenate(hit)
amp = [np.mean(hit[tr[:, 3] == a]) for a in (0.6, 1.0, 1.5)]
dur = [np.mean(hit[(tr[:, 1] * 1e3 >= lo) & (tr[:, 1] * 1e3 < hi)]) for lo, hi in ((50, 150), (150, 300), (300, 501))]
fr = [np.mean(hit[(tr[:, 2] >= lo) & (tr[:, 2] < hi)]) for lo, hi in ((13, 18), (18, 24), (24, 30.01))]
print('HMM strata amp', np.round(amp, 2), 'dur', np.round(dur, 2), 'freq', np.round(fr, 2))
print('mixed burst state peak', R['f'][R['psd'].mean(0)[k].argmax()])
for c in ('mixed','close','overlap','null_ap','null_nb','null_tr'):
    b, RR = best(c); R = RR[b]; k = bstate(R); m = R['psd'].mean(0); f = R['f']
    print(c, 'best run', b, 'state peaks', [float(f[(f>=3)][m[q,f>=3].argmax()]) for q in range(3)], 'burst state', k)
