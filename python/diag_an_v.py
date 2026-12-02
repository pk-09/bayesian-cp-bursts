"""Rank-normalized split R-hat, bulk/tail ESS and MCSE (Vehtari et al. 2021) from diag_parts_all."""
import glob, json, numpy as np, pickle
from scipy.stats import norm, rankdata


def autocov(x):
    n = len(x); f = np.fft.fft(x - x.mean(), 2 * n); a = np.fft.ifft(f * np.conj(f))[:n].real / n
    return a


def ess_raw(ch):                         # ch: chains x draws
    m, n = ch.shape
    if n < 4 or np.all(ch.var(1) == 0): return np.nan
    acov = np.array([autocov(c) for c in ch]); W = acov[:, 0].mean() * n / (n - 1)
    B = n * ch.mean(1).var(ddof=1) if m > 1 else 0.0
    vp = (n - 1) / n * W + B / n
    if vp <= 0: return np.nan
    rho = 1 - (W - acov.mean(0)) / vp; rho[0] = 1
    s, t = 0.0, 0; prev = np.inf
    while t + 1 < n:
        p = rho[t] + rho[t + 1]
        if p < 0: break
        p = min(p, prev); s += p; prev = p; t += 2
    tau = -1 + 2 * s
    return m * n / max(tau, 1 / np.log10(m * n))


def split(ch):
    n = ch.shape[1] // 2; return np.vstack([ch[:, :n], ch[:, -n:]])


def rnorm(ch):
    r = rankdata(ch.ravel(), method='average').reshape(ch.shape); S = ch.size
    return norm.ppf((r - 3 / 8) / (S - 1 / 4))


def rhat_raw(ch):
    m, n = ch.shape; W = ch.var(1, ddof=1).mean(); B = n * ch.mean(1).var(ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / W) if W > 0 else np.nan


def diagnostics(ch):
    ch = np.asarray(ch, float)
    if np.all(np.isnan(ch)) or np.nanvar(ch) == 0: return None
    ch = ch[:, ~np.isnan(ch).any(0)]
    s = split(ch)
    rb = rhat_raw(rnorm(s)); f = np.abs(ch - np.median(ch)); rf = rhat_raw(rnorm(split(f)))
    eb = ess_raw(rnorm(s))
    q05, q95 = np.quantile(ch, [0.05, 0.95])
    et = np.nanmin([ess_raw(split((ch <= q05).astype(float))), ess_raw(split((ch >= q95).astype(float)))])
    em = ess_raw(s)
    return dict(rhat=max(rb, rf), ess_bulk=eb, ess_tail=et, mcse=ch.std(ddof=1) / np.sqrt(em) if em and em > 0 else np.nan,
                sd=ch.std(ddof=1), mean=ch.mean())


if __name__ == '__main__':
    res = {}
    for c in range(1, 24):
        P = [pickle.load(open(f'diag_parts_all/{c}_{r}.pkl', 'rb')) for r in (1, 2, 3)]
        for win, nd in (('13', 13), ('200', 201)):
            out = {}
            for k in ('tau', 'centroid', 'rate', 'dur', 'peak'):
                out[k] = diagnostics(np.array([p['scal'][k][:nd] for p in P]))
            zs = np.array([p['zs'][:nd] for p in P])          # chains x draws x 239 time points (every 50th)
            bs = np.array([p['bs'][:nd] for p in P])          # chains x draws x 36 freqs
            out['z'] = [diagnostics(zs[:, :, j]) for j in range(zs.shape[2])]
            out['b'] = [diagnostics(bs[:, :, j]) for j in range(bs.shape[2])]
            res[(c, win)] = out
    pickle.dump(res, open('diag_res_v.pkl', 'wb'))

    def summ(win, key):
        v = [res[(c, win)][key] for c in range(1, 24)]
        v = [x for x in v if x is not None]
        return v
    for win in ('13', '200'):
        print(f'==== window: first {win} post-burn-in draws per chain, 3 chains ====')
        for k in ('tau', 'centroid', 'rate', 'dur'):
            v = summ(win, k)
            rh = np.array([x['rhat'] for x in v]); eb = np.array([x['ess_bulk'] for x in v]); et = np.array([x['ess_tail'] for x in v])
            mc = np.array([x['mcse'] for x in v])
            print(f'{k:8s} controls {len(v)}: R-hat median {np.nanmedian(rh):.3f} max {np.nanmax(rh):.3f} (>1.01 in {np.sum(rh > 1.01)}); '
                  f'ESS bulk median {np.nanmedian(eb):.0f} min {np.nanmin(eb):.0f}; ESS tail median {np.nanmedian(et):.0f} min {np.nanmin(et):.0f}; '
                  f'MCSE median {np.nanmedian(mc):.3g} max {np.nanmax(mc):.3g}')
        for key in ('z', 'b'):
            allv = [x for c in range(1, 24) for x in res[(c, win)][key] if x is not None]
            rh = np.array([x['rhat'] for x in allv]); eb = np.array([x['ess_bulk'] for x in allv])
            rel = np.array([x['mcse'] / abs(x['mean']) for x in allv if x['mean'] != 0])
            print(f'normalized {key}-entries ({len(allv)}): R-hat median {np.nanmedian(rh):.3f}, 95th pct {np.nanpercentile(rh, 95):.3f}, max {np.nanmax(rh):.3f}; '
                  f'ESS bulk median {np.nanmedian(eb):.0f}, 5th pct {np.nanpercentile(eb, 5):.0f}; relative MCSE median {np.nanmedian(rel):.2%}, 95th pct {np.nanpercentile(rel, 95):.2%}')
        bad = [c for c in range(1, 24) if res[(c, win)]['rate'] is not None and res[(c, win)]['rate']['rhat'] > 1.05]
        print('controls with R-hat > 1.05 for burst rate:', bad)
