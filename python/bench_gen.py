"""Simulation benchmark: generate data with known events and fit all methods.
256 Hz, 200 s per data set, background 1/f noise (flat below 1 Hz, sd 1).
Conditions
  mixed    bursts with random frequency 13-30 Hz, amplitude {0.6, 1.0, 1.5},
           duration (envelope FWHM) 50-500 ms, ~30/min, >=0.5 s apart; + 10 Hz alpha
  close    pairs of 20 Hz bursts (amp 1.0, FWHM 100-200 ms) with 100-300 ms edge gaps; + alpha
  overlap  22 Hz bursts (amp 1.0, FWHM 100-300 ms) + 12 Hz bursts, half of them
           co-occurring with a 22 Hz burst (centre offset +-100 ms); + alpha
  null_ap  1/f noise only
  null_nb  1/f noise + stationary narrowband 20 Hz process (filtered noise, 18-22 Hz, sd 0.5)
  null_tr  1/f noise + isolated broadband transients (biphasic 4 ms pulses, amp 6, ~20/min)
Methods: full 15-lag Bayesian NNCP, no-lag Bayesian NNCP, TF-NMF (all rank 3),
         band-pass 13-30 Hz + Hilbert amplitude envelope."""
import sys, numpy as np, pickle
from multiprocessing import Pool
sys.path.insert(0, '.')
from lib import *
from scipy.signal import firwin, filtfilt, hilbert

N = 51200
t = np.arange(N) / FS
NJ = np.round(TOI * FS).astype(int) + 7          # x index of each factor sample


def pink(rng):
    w = np.fft.rfft(rng.standard_normal(N)); f = np.fft.rfftfreq(N, 1 / FS)
    x = np.fft.irfft(w / np.sqrt(np.maximum(f, 1.0)), N); return x / x.std()


def narrowband(rng, lo, hi, sd):
    w = np.fft.rfft(rng.standard_normal(N)); f = np.fft.rfftfreq(N, 1 / FS)
    w[(f < lo) | (f > hi)] = 0
    x = np.fft.irfft(w, N); return sd * x / x.std()


def alpha(rng):
    am = 0.7 + 0.3 * np.sin(2 * np.pi * 0.05 * t + rng.uniform(0, 6.3))
    return am * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.3))


def burst(c, d, f, a, rng):
    s = d / 2.3548
    lo, hi = np.searchsorted(t, c - 4 * s), np.searchsorted(t, c + 4 * s)
    y = np.zeros(N)
    tt = t[lo:hi]
    y[lo:hi] = a * np.exp(-0.5 * ((tt - c) / s) ** 2) * np.sin(2 * np.pi * f * tt + rng.uniform(0, 2 * np.pi))
    return y


def simulate(cond, seed):
    rng = np.random.default_rng(10_000 + 97 * seed + {'mixed': 1, 'close': 2, 'overlap': 3, 'null_ap': 4, 'null_nb': 5, 'null_tr': 6}[cond] * 1000)
    x = pink(rng); truth = []          # truth rows: centre, fwhm, freq, amp
    if cond in ('mixed', 'close', 'overlap'):
        x = x + alpha(rng)
    if cond == 'mixed':
        c = 1.0
        while True:
            d = rng.uniform(0.05, 0.5); c += d / 2 + 0.5 + rng.exponential(1.0)
            if c + d / 2 > N / FS - 0.5: break
            f = rng.uniform(13, 30); a = rng.choice([0.6, 1.0, 1.5])
            x += burst(c, d, f, a, rng); truth.append((c, d, f, a)); c += d / 2
    elif cond == 'close':
        c = 1.0
        while True:
            d1, d2, g = rng.uniform(0.1, 0.2), rng.uniform(0.1, 0.2), rng.uniform(0.1, 0.3)
            c1 = c + 1.0 + rng.exponential(0.5) + d1 / 2; c2 = c1 + d1 / 2 + g + d2 / 2
            if c2 + d2 / 2 > N / FS - 0.5: break
            for cc, dd in ((c1, d1), (c2, d2)):
                x += burst(cc, dd, 20.0, 1.0, rng); truth.append((cc, dd, 20.0, 1.0))
            c = c2 + d2 / 2
    elif cond == 'overlap':
        c = 1.0
        while True:
            d = rng.uniform(0.1, 0.3); c += d / 2 + 0.6 + rng.exponential(1.2)
            if c + d / 2 > N / FS - 0.6: break
            x += burst(c, d, 22.0, 1.0, rng); truth.append((c, d, 22.0, 1.0))
            if rng.random() < 0.5:     # co-occurring 12 Hz burst
                x += burst(c + rng.uniform(-0.1, 0.1), rng.uniform(0.15, 0.4), 12.0, 1.0, rng)
            c += d / 2
        c = 1.0                         # plus independent 12 Hz bursts
        while True:
            c += 0.5 + rng.exponential(3.0)
            if c > N / FS - 0.6: break
            x += burst(c, rng.uniform(0.15, 0.4), 12.0, 1.0, rng)
    elif cond == 'null_nb':
        x = x + narrowband(rng, 18, 22, 0.5)
    elif cond == 'null_tr':
        c = 1.0
        while True:
            c += 0.5 + rng.exponential(2.5)
            if c > N / FS - 0.5: break
            s = 0.002; tt = t - c
            x += 6 * (-tt / s) * np.exp(0.5 - 0.5 * (tt / s) ** 2) * (np.abs(tt) < 0.02)
    return x, np.array(truth).reshape(-1, 4)


B = firwin(257, [13, 30], pass_zero=False, fs=FS)


def fit(args):
    cond, seed = args
    x, truth = simulate(cond, seed)
    E = tde_embed(x, 15); Y = mtmconvol_pow(E)
    Ff, bf, ef = bayes_cp(Y, seed=seed + 1)
    Fn, bn, en = bayes_cp(Y[7:8], seed=seed + 1)
    W, H = nmf(Y[7], 3, seed=seed)
    env = np.abs(hilbert(filtfilt(B, [1.0], x)))[NJ]
    # true beta power envelope on the factor grid, for oracle selection
    tp = np.zeros(len(NJ))
    for c, d, f, a in truth:
        s = d / 2.3548; tp += (a * np.exp(-0.5 * ((NJ / FS - c) / s) ** 2)) ** 2
    print(cond, seed, (bf, ef), (bn, en), flush=True)
    return (cond, seed), dict(truth=truth, tp=tp, full=Ff, nolag=Fn, nmf=(None, W, H), bp=env,
                              iters=dict(full=(bf, ef), nolag=(bn, en)))


if __name__ == '__main__':
    jobs = [(c, s) for c in ('mixed', 'close', 'overlap') for s in range(10)] + \
           [(c, s) for c in ('null_ap', 'null_nb', 'null_tr') for s in range(5)]
    with Pool(2) as p:
        res = dict(p.map(fit, jobs, chunksize=1))
    pickle.dump(res, open('bench.pkl', 'wb'))
    print('done')
