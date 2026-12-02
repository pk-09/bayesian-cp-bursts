"""Per-state and union-of-beta-states agreement with the full method (K = 4, 6, 8; best run)."""
import sys, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); exec(open(H + '/real_hmm_K_v2.py').read().split("for K in (3, 4, 6, 8):")[0])
def agree(sel, R):
    f1 = []; rz = []; rate = []
    for i in range(23):
        a = R['alp'][i]; s = np.isin(a.argmax(1), sel).astype(int); d = np.diff(np.r_[0, s, 0])
        ev = np.c_[(np.where(d == 1)[0] + OFF) / 100, (np.where(d == -1)[0] + OFF) / 100]; ev = ev[(ev[:, 0] >= T0) & (ev[:, 0] <= T1)]
        rate.append(len(ev) / (NA / 100 / 60)); on = A['full']['rows'][i]['on'] / 100 + OFFS
        p = np.mean(np.abs(ev[:, 0][:, None] - on[None, :]).min(1) <= 0.05); rr = np.mean(np.abs(on[:, None] - ev[:, 0][None, :]).min(1) <= 0.05)
        f1.append(2 * p * rr / (p + rr) if p + rr else 0)
        tz = np.arange(len(A['full']['fac'][i])) / 100 + OFFS; ta = (np.arange(len(a)) + OFF) / 100
        rz.append(np.corrcoef(A['full']['fac'][i], np.interp(tz, ta, a[:, sel].sum(1)))[0, 1])
    return np.median(f1), np.median(rz), np.mean(rate)
for K in (4, 6, 8):
    RR = {r: load(K, r) for r in (1, 2, 3)}; b = min(RR, key=lambda r: RR[r]['fe']); R = RR[b]; f = R['f']; m = R['psd'].mean(0)
    pk = [float(f[(f >= 3) & (f <= 40)][m[q, (f >= 3) & (f <= 40)].argmax()]) for q in range(K)]
    beta = [q for q in range(K) if 13 <= pk[q] <= 30]
    print(f'K={K}: state peaks {pk}')
    for q in range(K):
        F, r, rt = agree([q], R); print(f'   state {q} ({pk[q]} Hz): onset F1 {F:.2f}, corr {r:.2f}, rate {rt:.1f}/min')
    if len(beta) > 1:
        F, r, rt = agree(beta, R); print(f'   union of beta-peaked states {beta}: onset F1 {F:.2f}, corr {r:.2f}, rate {rt:.1f}/min')
