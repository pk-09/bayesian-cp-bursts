"""Cross-chain MCMC diagnostics. For each control: 3 chains (Python reimplementation, seeds
1000c + r), burn-in by Geweke exactly as in the paper, then 200 post-burn-in iterations
(past the FWSR stop, which is recorded). Per retained draw, label-invariant functions of the
beta component (selected by the paper's rule in that draw) are stored."""
import sys, glob, os, numpy as np, pickle
from multiprocessing import Pool
sys.path.insert(0, '.')
import lib
from lib import *
import burst_detection_final as bd
from scipy.io import loadmat
FILES = sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
NPOST = 200
os.makedirs('diag_parts', exist_ok=True)

src = open('lib.py').read()
src = src.replace("        if it % 2 == 0 and found and it > burnin + 10:\n",
                  "        if found and it >= burnin + NPOST_:\n            final = it\n            break\n        if it % 2 == 0 and found and it > burnin + 10 and fwsr_it is None:\n")
src = src.replace("            if okl and _fwsr(T, 0.2):\n                final = it\n                break\n",
                  "            if okl and _fwsr(T, 0.2):\n                fwsr_it = it\n")
src = src.replace("    burnin, found, final = 100, False, max_iter\n", "    burnin, found, final = 100, False, max_iter\n    fwsr_it = None\n")
src = src.replace("    return hist, burnin, final\n", "    return hist, burnin, final, fwsr_it, np.array(tau_h)\n", 1)
ns = {'NPOST_': NPOST}; exec(compile(src, 'libdiag', 'exec'), ns)


def funcs(F, tau):
    L, Fr, T = F
    pk = FOI[Fr.argmax(0)]; cand = [k for k in range(3) if 13 <= pk[k] <= 30]
    if not cand:
        return None
    k = max(cand, key=lambda q: pk[q])
    b = Fr[:, k] / Fr[:, k].sum()
    z = T[:, k] * L[:, k].sum() * Fr[:, k].sum()
    x = z[:bd.N_ANALYSIS]; thr = 4.1 * np.median(x); s, e = bd.epochs(x, thr)
    d = bd.vinding_durations(z, x, thr)
    return dict(tau=tau, peak=pk[k], centroid=float((b * FOI).sum()), rate=len(s) / 1.95,
                dur=1e3 * np.median(d) if len(d) else np.nan, z=z / z.mean(), b=b)


def run(a):
    c, r = a
    fn = f'diag_parts/{c}_{r}.pkl'
    if os.path.exists(fn):
        return
    Y = mtmconvol_pow(loadmat(FILES[c - 1])['embedded_data'])
    hist, b, e, fw, tau = ns['gibbs_nncp'](Y, 3, 600, 1000 * c + r)
    out = [funcs(hist[i], tau[i]) for i in range(b - 1, e)]
    zs = np.array([o['z'] for o in out if o is not None]); bs = np.array([o['b'] for o in out if o is not None])
    keep = {k: np.array([o[k] if o is not None else np.nan for o in out]) for k in ('tau', 'peak', 'centroid', 'rate', 'dur')}
    pickle.dump(dict(b=b, e=e, fwsr=fw, scal=keep, zmean=zs.mean(0), bmean=bs.mean(0), zs=zs[:, ::50], bs=bs), open(fn, 'wb'))
    print(c, r, b, e, fw, flush=True)


if __name__ == '__main__':
    jobs = [(c, r) for c in range(1, 24) for r in (1, 2, 3)]
    with Pool(2) as p:
        p.map(run, jobs, chunksize=1)
    print('done')
