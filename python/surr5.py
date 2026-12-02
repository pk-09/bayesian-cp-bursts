"""Surrogates 2-5 per control (surrogate 1 = surr.py, seed 5000 + c)."""
import sys, numpy as np, pickle
from multiprocessing import Pool
sys.path.insert(0, '.')
from surr import FILES, source, surrogate, loadmat
from lib import *
def run(a):
    c, k = a
    x = source(loadmat(FILES[c - 1])['embedded_data'])
    s = surrogate(x, np.random.default_rng(5000 + c + 100 * k))
    F, b, e = bayes_cp(mtmconvol_pow(tde_embed(s, 15)), seed=1000 * c + 7 + 10 * k)
    print(c, k, b, e, flush=True)
    return (c, k), dict(lag=F[0], freq=F[1], time=F[2], it=(b, e))
if __name__ == '__main__':
    jobs = [(c, k) for k in range(1, 5) for c in range(1, 24)]
    with Pool(2) as p:
        out = dict(p.map(run, jobs, chunksize=1))
    pickle.dump(out, open('surr5.pkl', 'wb')); print('done')
