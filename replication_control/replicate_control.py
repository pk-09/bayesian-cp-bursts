"""Control experiment: is the convergence gain of the lag mode due to the time shifts, or only to replicating the data?
Three tensors per control, same Bayesian NNCP sampler (Python), same seeds (1000*c + r, r = 1..3), same run rule
(rerun with seed + 100000*k until burn-in and stopping are reached within 500 iterations, at most 10 reruns):
  L: lagged tensor, 15 time-delay-embedded copies (the paper's model)
  U: 15 identical, unshifted copies of the central copy's spectrogram (replication without shifts)
  N: one copy (the two-way no-lag model)"""
import os, sys, glob, pickle, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'python'))
from lib import *
from scipy.io import loadmat
FILES = sorted(glob.glob(os.path.join(HERE, '..', 'results_tde15', 'control_*_tde15_results.mat')))
def tensor(c, cond):
    E = loadmat(FILES[c - 1])['embedded_data']
    if cond == 'L': return mtmconvol_pow(E)
    P = mtmconvol_pow(E[7:8])
    return np.repeat(P, 15, axis=0) if cond == 'U' else P
def job(a):
    cond, c, r = a; Y = tensor(c, cond); att = []
    for k in range(11):
        seed = 1000 * c + r + 100000 * k
        F, b, e = bayes_cp(Y, seed=seed); att.append((seed, b, e))
        if e < 500: break
    print(cond, c, r, 'attempts', len(att), 'b,e', b, e, flush=True)
    return (cond, c, r), dict(F=F, attempts=att, valid=e < 500)
if __name__ == '__main__':
    conds = sys.argv[1:] or ['U', 'L', 'N']
    tasks = [(cd, c, r) for cd in conds for c in range(1, 24) for r in (1, 2, 3)]
    with Pool(2) as p: out = dict(p.map(job, tasks, chunksize=1))
    for cd in conds: pickle.dump({k: v for k, v in out.items() if k[0] == cd}, open(f'repl_{cd}.pkl', 'wb'))
    print('ALL DONE')
