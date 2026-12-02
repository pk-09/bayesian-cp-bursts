"""Phase-randomised surrogate test. For each control: rebuild the source signal from the
15-lag embedding, randomise Fourier phases (same amplitude spectrum, no burst structure),
run the full pipeline (15 lags, Bayesian NNCP rank 3, one Gibbs run), keep the factors."""
import sys, glob, numpy as np, pickle
from multiprocessing import Pool
from scipy.io import loadmat
sys.path.insert(0, '.')
from lib import *

FILES = sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))


def source(E):                      # row i = x[14 - i + m]
    return np.r_[E[14, :14], E[0]]


def surrogate(x, rng):
    X = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0, 2 * np.pi, len(X)); ph[0] = 0
    if len(x) % 2 == 0: ph[-1] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), len(x)) + x.mean()


def run(c):
    x = source(loadmat(FILES[c - 1])['embedded_data'])
    s = surrogate(x, np.random.default_rng(5000 + c))
    assert np.allclose(np.abs(np.fft.rfft(s - s.mean())), np.abs(np.fft.rfft(x - x.mean())), rtol=1e-6, atol=1e-6)
    F, b, e = bayes_cp(mtmconvol_pow(tde_embed(s, 15)), seed=1000 * c + 7)
    print(c, b, e, flush=True)
    return c, dict(lag=F[0], freq=F[1], time=F[2], it=(b, e))


if __name__ == '__main__':
    with Pool(2) as p:
        out = dict(p.map(run, range(1, 24), chunksize=1))
    pickle.dump(out, open('surr.pkl', 'wb')); print('done')
