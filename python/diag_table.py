"""Build Table B1 from diag_res*.pkl, excluding the controls with a deviating chain (11 and 14).
Scalars: median and max R-hat, median and min bulk ESS, median and max MCSE over controls.
Vectors (normalized beta spectrum and activation): median and 99th percentile of R-hat, median and
1st percentile of bulk ESS, median and 99th percentile of relative MCSE, over entries and controls."""
import sys, pickle, numpy as np
fn = sys.argv[1] if len(sys.argv) > 1 else 'diag_res_v.pkl'; res = pickle.load(open(fn, 'rb')); EX = (11, 14)
keep = [c for c in range(1, 24) if c not in EX]; out = {}
for w in ('13', '200'):
    for k in ('rate', 'dur', 'centroid', 'tau'):
        r = np.array([res[(c, w)][k]['rhat'] for c in keep]); e = np.array([res[(c, w)][k]['ess_bulk'] for c in keep])
        m = np.array([res[(c, w)][k]['mcse'] for c in keep])
        out[(w, k)] = dict(rhat_med=np.median(r), rhat_max=r.max(), eb_med=np.median(e), eb_min=e.min(), mcse_med=np.median(m), mcse_max=m.max())
    for k in ('b', 'z'):
        D = [d for c in keep for d in res[(c, w)][k]]
        r = np.array([d['rhat'] for d in D]); e = np.array([d['ess_bulk'] for d in D])
        m = np.array([d['mcse'] / abs(d['mean']) for d in D])
        out[(w, k)] = dict(rhat_med=np.median(r), rhat_max=np.percentile(r, 99), eb_med=np.median(e), eb_min=np.percentile(e, 1),
                           mcse_med=np.median(m), mcse_max=np.percentile(m, 99))
for key, v in out.items(): print(key, {a: round(float(b), 4) for a, b in v.items()})
