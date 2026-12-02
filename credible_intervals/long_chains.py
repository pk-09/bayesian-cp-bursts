"""Long Gibbs chains for the 23 controls: posterior uncertainty of the beta component and burst metrics.

Same model, tensor (15-lag TDE, LCMV parcel 14), sampler, seeds (1000*c + r, r = 1..3) and valid-run rule
(rerun with seed + 100000*k if burn-in + FWSR stop are not reached in 500 iterations, at most 10 reruns) as the
replication control (repl/replicate_control.py, condition L). After the FWSR stop the chain is continued for
EXTRA further iterations; all post-burn-in draws are kept (thinned by THIN), relabeled jointly, and summarised.
One output file per (control, run), so the job can be resumed.
Usage: python long_chains.py [EXTRA] [THIN]"""
import sys, os, glob, pickle, itertools, time, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))
from lib import mtmconvol_pow, _geweke, _fwsr, _mttkrp
from scipy.stats import truncnorm
from scipy.io import loadmat
import burst_detection_final as bd

EXTRA = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
THIN = int(sys.argv[2]) if len(sys.argv) > 2 else 2
OUT = os.environ.get('OUT', os.path.join(HERE, 'out'))
FOI = np.arange(5, 41)
MULT = 4.1
FILES = sorted(glob.glob(os.path.join(HERE, '..', 'results_tde15', 'control_*_tde15_results.mat')))


def tensor(c):
    return mtmconvol_pow(loadmat(FILES[c - 1])['embedded_data'])


def gibbs_long(Y, R, seed, extra, thin, max_iter=500, a0=1e-6, b0=1e-6):
    rng = np.random.default_rng(seed)
    dims = Y.shape; nobs = Y.size
    lam = np.full(R, a0 / b0)
    F = [rng.exponential(1.0 / lam, size=(d, R)) for d in dims]
    YY = (Y ** 2).sum()

    def sq_err(F):
        G = [f.T @ f for f in F]
        return YY - 2 * (_mttkrp(Y, F, 2) * F[2]).sum() + (G[0] * G[1] * G[2]).sum()

    tau = rng.gamma(a0 + nobs / 2, 1.0 / (b0 + 0.5 * sq_err(F)))
    hist, lam_h, tau_h = [], [], []
    burnin, found, final = 100, False, None
    it = 0
    while True:
        it += 1
        a_l = a0 + sum(dims)
        for k in range(R):
            lam[k] = rng.gamma(a_l, 1.0 / (b0 + sum(f[:, k].sum() for f in F)))
        for n in range(3):
            M = _mttkrp(Y, F, n)
            o = [F[m] for m in range(3) if m != n]
            Gp = (o[0].T @ o[0]) * (o[1].T @ o[1])
            for r in range(R):
                prec = tau * Gp[r, r]
                if prec == 0:
                    F[n][:, r] = 0; continue
                cross = F[n] @ Gp[:, r] - F[n][:, r] * Gp[r, r]
                mu = (tau * (M[:, r] - cross) - lam[r]) / prec
                sd = 1 / np.sqrt(prec)
                d = np.atleast_1d(truncnorm.rvs(-mu / sd, np.inf, loc=mu, scale=sd, size=len(mu), random_state=rng))
                d[~np.isfinite(d) | (d < 0)] = 0
                F[n][:, r] = d
        tau = rng.gamma(a0 + nobs / 2, 1.0 / (b0 + 0.5 * sq_err(F)))
        lam_h.append(lam.copy()); tau_h.append(tau)
        # keep: every draw up to the stop (needed for the paper's b..e window); thinned afterwards
        if final is None or (it - final) % thin == 0:
            hist.append((it, [f.astype(np.float32) for f in F]))
        if final is None:
            if it % 2 == 0 and it > burnin + 10 and not found:
                L = np.array(lam_h[burnin:it]); T = np.array(tau_h[burnin:it])
                z = [(_geweke(L[:, r]) if L[:, r].std() > 1e-12 else 0) for r in range(R)]
                if all(abs(v) < 3 for v in z) and abs(_geweke(T)) < 3:
                    burnin, found = it, True
            if it % 2 == 0 and found and it > burnin + 10:
                L = np.array(lam_h[burnin:it]); T = np.array(tau_h[burnin:it])
                if all(_fwsr(L[:, r], 0.1) for r in range(R) if L[:, r].std() > 1e-12) and _fwsr(T, 0.2):
                    final = it
            if final is None and it >= max_iter:
                return None, burnin, max_iter, None, None
            if final is not None:
                hist = [(i, f) for i, f in hist if i >= burnin]     # drop burn-in
        elif it >= final + extra:
            break
    return hist, burnin, final, np.array(lam_h), np.array(tau_h)


def relabel(draws):
    """Decision-theoretic relabeling (same algorithm as lib.align_average) -> permutation per draw."""
    R = draws[0][0].shape[1]
    V = np.array([np.concatenate(s, axis=0) for s in draws], dtype=np.float64)
    mu = V.mean(0); sg = V.std(0, ddof=1) + 1e-300
    perms = list(itertools.permutations(range(R)))
    rng = np.random.default_rng(0)
    sp = np.array([rng.permutation(R) for _ in range(len(draws))])
    logs = np.log(sg).sum(0)
    # cost[s, r, q] = nll of draw s column r under label q
    prev = None
    for _ in range(100):
        cost = np.empty((len(draws), R, R))
        for q in range(R):
            cost[:, :, q] = logs[q] + (((V - mu[None, :, q:q + 1]) ** 2) / (2 * sg[None, :, q:q + 1] ** 2)).sum(1)
        # update reference (mu, sg) from current alignment
        al = np.stack([V[s][:, sp[s]] for s in range(len(draws))])
        mu = al.mean(0); sg = al.std(0, ddof=1) + 1e-300; logs = np.log(sg).sum(0)
        for q in range(R):
            cost[:, :, q] = logs[q] + (((V - mu[None, :, q:q + 1]) ** 2) / (2 * sg[None, :, q:q + 1] ** 2)).sum(1)
        newsp = np.array([perms[int(np.argmin([sum(cost[s, p[q], q] for q in range(R)) for p in perms]))] for s in range(len(draws))])
        if prev is not None and (newsp == prev).all():
            break
        prev = sp = newsp
    return sp, V


def ess(x):
    x = np.asarray(x, float); n = len(x)
    if n < 4 or x.std() == 0: return float(n)
    xc = x - x.mean(); f = np.fft.fft(xc, 2 * n); ac = np.fft.ifft(f * f.conj()).real[:n] / (xc @ xc)
    s = 0.0
    for k in range(0, n - 1, 2):                     # Geyer initial positive sequence
        p = ac[k] + ac[k + 1]
        if p < 0: break
        s += p
    return float(n / max(1.0, -1 + 2 * s))


def job(a):
    c, r = a
    fn = f'{OUT}/c{c:02d}_r{r}.pkl'
    if os.path.exists(fn): return fn
    t0 = time.time(); Y = tensor(c); att = []
    for k in range(11):
        seed = 1000 * c + r + 100000 * k
        hist, b, e, lam_h, tau_h = gibbs_long(Y, 3, seed, EXTRA, THIN)
        att.append((seed, b, e))
        if hist is not None: break
    if hist is None:
        pickle.dump(dict(valid=False, attempts=att), open(fn, 'wb')); return fn
    its = np.array([i for i, _ in hist]); draws = [[f[0], f[1], f[2]] for _, f in hist]   # lag, freq, time
    sp, _ = relabel(draws)
    Dl = np.stack([d[0][:, sp[s]] for s, d in enumerate(draws)])     # S x 15 x 3
    Df = np.stack([d[1][:, sp[s]] for s, d in enumerate(draws)])     # S x 36 x 3
    Dt = np.stack([d[2][:, sp[s]] for s, d in enumerate(draws)])     # S x T x 3
    del draws, hist
    scale = Dl.sum(1) * Df.sum(1)                                     # S x 3
    Z = Dt * scale[:, None, :]                                        # scale-invariant activation
    fn_ = Df / Df.sum(1, keepdims=True); ln_ = Dl / Dl.sum(1, keepdims=True)
    mfreq = fn_.mean(0); pk = FOI[mfreq.argmax(0)]
    cand = [q for q in range(3) if 13 <= pk[q] <= 30]
    kb = max(cand, key=lambda q: pk[q]) if cand else int(np.argmax(pk))
    short = its <= e                                                  # the paper's b..e window (13-ish draws)
    # per-draw burst metrics of the beta component (fixed paper multiplier)
    N = bd.N_ANALYSIS; met = []
    for s in range(len(its)):
        z = Z[s, :, kb].astype(float); x = z[:N]; thr = MULT * np.median(x)
        st, en = bd.epochs(x, thr); vd = 1e3 * bd.vinding_durations(z, x, thr)
        pks = [st_ + int(np.argmax(x[st_:en_])) for st_, en_ in zip(st, en)]
        met.append((FOI[Df[s, :, kb].argmax()], len(st) / (N / 6000), np.median(vd) if len(vd) else np.nan,
                    np.mean(x[pks]) / np.median(x) if pks else np.nan, its[s] <= e))
    met = np.array(met, float)
    q = lambda A: np.percentile(A, [2.5, 50, 97.5], axis=0).astype(np.float32)
    out = dict(valid=True, attempts=att, burnin=b, stop=e, n_iter=e + EXTRA, iters=its, kb=kb, peaks=pk,
               lam=lam_h, tau=tau_h, metrics=met,                     # cols: peak f, rate/min, median dur ms, peak/median, in b..e
               freq_mean=mfreq, freq_q=q(fn_), lag_mean=ln_.mean(0), lag_q=q(ln_),
               z_mean=Z.mean(0).astype(np.float32), z_sd=Z.std(0).astype(np.float32), z_q=q(Z),
               z_short=Z[short].mean(0).astype(np.float32),
               z_beta_draws=Z[::max(1, len(its) // 200), :, kb].astype(np.float32),
               ess={'rate': ess(met[~short.astype(bool), 1]) if (~short).sum() > 3 else np.nan,
                    'dur': ess(met[~short.astype(bool), 2]) if (~short).sum() > 3 else np.nan,
                    'tau': ess(tau_h[b:])},
               secs=time.time() - t0)
    pickle.dump(out, open(fn, 'wb'))
    print(f'c{c:02d} r{r}: attempts {len(att)} b {b} stop {e} draws {len(its)} kb {kb} pk {pk[kb]} '
          f'rate {np.median(met[:,1]):.1f} [{np.percentile(met[:,1],2.5):.1f},{np.percentile(met[:,1],97.5):.1f}] '
          f'{time.time()-t0:.0f}s', flush=True)
    return fn


if __name__ == '__main__':
    only = os.environ.get('ONLY')
    tasks = [(c, r) for c in range(1, 24) for r in (1, 2, 3)]
    if only: tasks = [tuple(map(int, only.split(',')))]
    procs = int(os.environ.get('PROCS', 2))
    if procs == 1: [job(t) for t in tasks]
    else:
        with Pool(procs) as p: list(p.imap_unordered(job, tasks, chunksize=1))
    print('ALL DONE', flush=True)
