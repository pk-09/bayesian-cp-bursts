"""Frequency grid of the Python port against FieldTrip's.

FieldTrip's mtmconvol evaluates the power at the requested frequencies rounded to the nearest multiple of
fs / (number of samples), i.e. at 5.0014 ... 40.0009 Hz for the embedded series of the paper; these are the
frequencies of the MATLAB tensors. The Python port (lib.mtmconvol_pow) uses the nominal 5, 6, ..., 40 Hz.
This script measures what the difference changes: (1) the two tensors of every control, and (2) one Gibbs
chain per control on each tensor with the same seed (1000 c + 1), compared through the beta activation, the
peak frequency and the burst metrics at 4.1 times the median.

Usage (from python/):  python freq_grid.py [n_processes]
The chains are stored in freq_grid.pkl and are not run again if that file exists.
"""
import sys, os, glob, pickle, numpy as np
from multiprocessing import Pool
from scipy.io import loadmat
sys.path.insert(0, '.')
from lib import mtmconvol_pow, bayes_cp, fieldtrip_foi, FOI
import burst_detection_final as bd

FILES = sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))


def load(c):
    m = loadmat(FILES[c - 1]); E = m['embedded_data'].astype(float)
    grid = fieldtrip_foi(E.shape[1])
    assert np.array_equal(grid, m['foi'].ravel().astype(float)), 'fieldtrip_foi differs from the stored foi'
    return E, grid


def tensors(c):
    """relative RMS difference and largest relative difference of single entries between the two tensors"""
    E, grid = load(c); Yn = mtmconvol_pow(E); Yg = mtmconvol_pow(E, foi=grid)
    return c, (float(np.sqrt(((Yn - Yg) ** 2).mean()) / np.sqrt((Yg ** 2).mean())), float(np.abs(grid - FOI).max()))


def metrics(F):
    lg, fr, tm = F[0], F[1], F[2]; pk = FOI[fr.argmax(0)]
    k = max([q for q in range(3) if 13 <= pk[q] <= 30], key=lambda q: pk[q])         # selection rule of the paper
    z = tm[:, k] * lg[:, k].sum() * fr[:, k].sum(); x = z[:bd.N_ANALYSIS]; thr = 4.1 * np.median(x)
    s, e = bd.epochs(x, thr); d = 1e3 * bd.vinding_durations(z, x, thr)
    return z, pk[k], len(s), float(np.median(d))


def chains(c):
    E, grid = load(c); out = {}
    for name, foi in (('nominal', FOI), ('grid', grid)):
        F, b, e = bayes_cp(mtmconvol_pow(E, foi=foi), seed=1000 * c + 1); out[name] = (metrics(F), b, e)
    print(c, [(out[n][1], out[n][2]) for n in out], file=sys.stderr, flush=True)
    return c, out


if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    with Pool(nproc) as p:
        T = dict(p.map(tensors, range(1, 24), chunksize=1))
        if os.path.exists('freq_grid.pkl'): R = pickle.load(open('freq_grid.pkl', 'rb'))
        else:
            R = dict(p.map(chains, range(1, 24), chunksize=1)); pickle.dump(R, open('freq_grid.pkl', 'wb'))
    t = np.array([T[c][0] for c in range(1, 24)])
    print('frequencies: nominal 5, 6, ..., 40 Hz against FieldTrip grid; largest offset %.4f Hz' % max(T[c][1] for c in T))
    print('tensors, 23 controls: relative RMS difference median %.2e, range %.2e to %.2e' % (np.median(t), t.min(), t.max()))
    print('\nGibbs chain with seed 1000 c + 1 on the nominal / grid tensor')
    rows = []
    for c in range(1, 24):
        (zn, pn, nn, dn), bn, en = R[c]['nominal']; (zg, pg, ng, dg), bg, eg = R[c]['grid']
        rows.append((c, bn, en, bg, eg, np.corrcoef(zn, zg)[0, 1], pn, pg, nn, ng, dn, dg, en < 500, eg < 500))
        print('control %2d: burn-in, stop %3d, %3d / %3d, %3d | activation corr %.6f | peak %2d / %2d Hz | bursts %3d / %3d | median duration %.1f / %.1f ms | valid %s / %s' % rows[-1])
    A = np.array([r[:12] for r in rows], float); ok = np.array([r[12] and r[13] for r in rows])
    print('\nsame burn-in and stopping iteration on both tensors: %d of 23 controls' % ((A[:, 1] == A[:, 3]) & (A[:, 2] == A[:, 4])).sum())
    print('valid first attempt on both tensors: %d of 23 (not valid: controls %s)' % (ok.sum(), ', '.join(str(int(c)) for c in A[~ok, 0])))
    print('over the valid ones: activation corr median %.6f, min %.6f; same peak frequency in %d of %d; burst count difference: median %.1f, max %d; '
          'difference of the median duration: median %.2f ms, max %.2f ms' % (np.median(A[ok, 5]), A[ok, 5].min(), (A[ok, 6] == A[ok, 7]).sum(), ok.sum(),
          np.median(np.abs(A[ok, 8] - A[ok, 9])), np.abs(A[ok, 8] - A[ok, 9]).max(), np.median(np.abs(A[ok, 10] - A[ok, 11])), np.abs(A[ok, 10] - A[ok, 11]).max()))
    print('group mean over the valid ones: bursts %.2f (nominal), %.2f (grid); median duration %.2f ms (nominal), %.2f ms (grid)' % (
        A[ok, 8].mean(), A[ok, 9].mean(), A[ok, 10].mean(), A[ok, 11].mean()))
