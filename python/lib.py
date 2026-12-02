"""Python port of the tensor pipeline used in the paper, for the comparison analyses.

tde_embed      = osl-dynamics time_embed (same as tde_embed.m)
mtmconvol_pow  = FieldTrip ft_freqanalysis/mtmconvol, Hanning taper, power
                 (at the nominal frequencies 5, 6, ..., 40 Hz; see fieldtrip_foi)
gibbs_nncp     = BayesianNNCP_Gibbs.m (Yang): exponential priors, Gamma noise,
                 truncated-normal column updates, Geweke burn-in, FWSR stop
align_average  = create_component_history + align_component_history +
                 apply_permutations_and_average (decision-theoretic relabeling)
nmf            = standard Frobenius NMF (TF-NMF baseline, HALS updates)
"""
import itertools
import numpy as np
from scipy.stats import truncnorm, t as student_t

FS = 256.0
FOI = np.arange(5, 41, dtype=float)
TOI = np.round(np.arange(1, 120.0001, 0.01), 2)


# ------------------------------------------------------------------ embedding
def tde_embed(x, n_emb):
    """Row 0 = x(t + k) (most advanced) ... row n-1 = x(t - k), k = n_emb // 2."""
    n = len(x)
    return np.stack([x[n_emb - 1 - i: n - i] for i in range(n_emb)])


# ------------------------------------------------------------------ FieldTrip mtmconvol
def fieldtrip_foi(n_samples, fs=FS, foi=FOI):
    """Frequencies at which FieldTrip's mtmconvol evaluates the power: the requested foi rounded to the
    nearest multiple of fs / n_samples (n_samples = length of the data, 51186 for the embedded series of
    the paper, giving 5.0014 ... 40.0009 Hz, at most 0.0025 Hz from the requested values). These are the
    values stored as foi by the MATLAB pipeline."""
    return np.round(np.asarray(foi, float) * n_samples / fs) * fs / n_samples


def mtmconvol_pow(data, fs=FS, foi=FOI, toi=TOI, cycles=5.0):
    """data: channels x samples, time axis starts at 0.
    Power at (channel, foi, toi):  (2/N_f) |sum_m x(n_t + m) w_f(m)|^2,
    w_f(m) = h_f(m) exp(i 2 pi f m / fs) with h_f a unit-norm Hanning taper
    of N_f = round(cycles/f * fs) samples centred on n_t = round(toi * fs).

    Frequencies: the default foi are the nominal 5, 6, ..., 40 Hz, and all Python analyses of the paper
    use them. FieldTrip (the MATLAB pipeline) uses fieldtrip_foi(data.shape[1]) instead; with
    foi=fieldtrip_foi(data.shape[1]) this function reproduces the FieldTrip tensor to rounding error
    (relative difference at most 4e-14 in the sum, the maximum and 60 test entries of each of the 23
    tensors of the paper). The nominal and the FieldTrip tensors differ by about 0.05% (relative RMS),
    with no effect on the results: see freq_grid.py and ../outputs/analyses/freq_grid.txt."""
    data = np.atleast_2d(np.asarray(data, float))
    data = data - data.mean(axis=1, keepdims=True)          # FieldTrip polyremoval 0
    idx = np.round(toi * fs).astype(int)
    out = np.empty((data.shape[0], len(foi), len(idx)))
    nfft = 1
    while nfft < data.shape[1] + int(round(cycles / foi.min() * fs)):
        nfft *= 2
    Xc = np.fft.fft(data, nfft, axis=1)
    for j, f in enumerate(foi):
        N = int(round(cycles / f * fs))
        k = np.arange(1, N + 1)
        h = 0.5 * (1 - np.cos(2 * np.pi * k / (N + 1)))      # MATLAB hanning(N)
        h /= np.linalg.norm(h)
        m = np.arange(N) - (N - 1) / 2.0
        w = h * np.exp(1j * 2 * np.pi * f * m / fs)
        # y(n) = sum_m x(n + m) w(m)  ->  correlate: conv with reversed w
        wr = w[::-1]
        W = np.fft.fft(wr, nfft)
        y = np.fft.ifft(Xc * W[None, :], axis=1)
        # conv index n + (N-1) corresponds to centre at n + (N-1)/2 ... handle half-sample
        shift = int(np.floor((N - 1) / 2.0))                 # centre offset (even N: lower middle)
        out[:, j, :] = (2.0 / N) * np.abs(y[:, idx + (N - 1) - shift]) ** 2
    return out


# ------------------------------------------------------------------ Gibbs NNCP
def _sd0(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return 0.0
    g0 = x.var()
    if g0 == 0 or np.isnan(g0):
        return 0.0
    L = int(np.floor(n ** (1 / 3)))
    xm = x - x.mean()
    g = np.array([(xm[:n - l] * xm[l:]).sum() / n for l in range(1, L + 1)])
    w = 1 - np.arange(1, L + 1) / (L + 1)
    s = g0 + 2 * (w * g).sum()
    return s if s >= 0 and np.isfinite(s) else max(g0, 0)


def _geweke(x, f1=0.1, f2=0.5):
    n = len(x)
    y1 = x[: int(np.floor(f1 * n))]
    y2 = x[int(np.ceil((1 - f2) * n)):]
    return (y1.mean() - y2.mean()) / np.sqrt(_sd0(y1) / len(y1) + _sd0(y2) / len(y2))


def _fwsr(x, eps, alpha=0.05):
    n = len(x)
    hw = student_t.ppf(1 - alpha / 2, n - 1) * np.sqrt(_sd0(x) / n)
    return hw < eps


def _mttkrp(Y, F, n):
    if n == 0:
        return np.einsum('ijk,jr,kr->ir', Y, F[1], F[2], optimize=True)
    if n == 1:
        return np.einsum('ijk,ir,kr->jr', Y, F[0], F[2], optimize=True)
    return np.einsum('ijk,ir,jr->kr', Y, F[0], F[1], optimize=True)


def gibbs_nncp(Y, R=3, max_iter=500, seed=0, a0=1e-6, b0=1e-6, verbose=False):
    """Returns factor history (list of [A,B,C]), burn-in, final iter."""
    rng = np.random.default_rng(seed)
    dims = Y.shape
    nobs = Y.size
    lam = np.full(R, a0 / b0)
    F = [rng.exponential(1.0 / lam, size=(d, R)) for d in dims]
    YY = (Y ** 2).sum()

    def sq_err(F):
        G = [f.T @ f for f in F]
        XX = (G[0] * G[1] * G[2]).sum()
        YX = (_mttkrp(Y, F, 2) * F[2]).sum()
        return YY - 2 * YX + XX

    tau = rng.gamma(a0 + nobs / 2, 1.0 / (b0 + 0.5 * sq_err(F)))
    hist, lam_h, tau_h = [], [], []
    burnin, found, final = 100, False, max_iter
    for it in range(1, max_iter + 1):
        a_l = a0 + sum(dims)
        for k in range(R):
            lam[k] = rng.gamma(a_l, 1.0 / (b0 + sum(f[:, k].sum() for f in F)))
        for n in range(3):
            M = _mttkrp(Y, F, n)
            others = [F[m] for m in range(3) if m != n]
            Gp = (others[0].T @ others[0]) * (others[1].T @ others[1])   # R x R
            for r in range(R):
                prec = tau * Gp[r, r]
                if prec == 0:
                    F[n][:, r] = 0
                    continue
                cross = F[n] @ Gp[:, r] - F[n][:, r] * Gp[r, r]
                mu = (tau * (M[:, r] - cross) - lam[r]) / prec
                sd = 1 / np.sqrt(prec)
                a = -mu / sd
                draw = np.atleast_1d(truncnorm.rvs(a, np.inf, loc=mu, scale=sd, size=len(mu), random_state=rng))
                draw[~np.isfinite(draw) | (draw < 0)] = 0
                F[n][:, r] = draw
        tau = rng.gamma(a0 + nobs / 2, 1.0 / (b0 + 0.5 * sq_err(F)))
        hist.append([f.copy() for f in F]); lam_h.append(lam.copy()); tau_h.append(tau)
        if it % 2 == 0 and it > burnin + 10 and not found:
            L = np.array(lam_h[burnin:it]); T = np.array(tau_h[burnin:it])
            z = [(_geweke(L[:, r]) if L[:, r].std() > 1e-12 else 0) for r in range(R)]
            if all(abs(v) < 3 for v in z) and abs(_geweke(T)) < 3:
                burnin, found = it, True
        if it % 2 == 0 and found and it > burnin + 10:
            L = np.array(lam_h[burnin:it]); T = np.array(tau_h[burnin:it])
            okl = all(_fwsr(L[:, r], 0.1) for r in range(R) if L[:, r].std() > 1e-12)
            if okl and _fwsr(T, 0.2):
                final = it
                break
        if verbose and it % 50 == 0:
            print(it, flush=True)
    return hist, burnin, final


def align_average(hist, burnin, final):
    """Decision-theoretic relabeling of samples burnin..final (MATLAB indices,
    as in create_component_history(fh, b, e)) and averaging of samples b..e."""
    samp = hist[burnin - 1: final]                     # MATLAB fh(b:e,:)
    R = samp[0][0].shape[1]
    V = np.array([np.concatenate([f for f in s], axis=0) for s in samp])  # S x L x R
    mu = V.mean(axis=0)
    sg = V.std(axis=0, ddof=1) + 1e-300
    perms = list(itertools.permutations(range(R)))
    rng = np.random.default_rng(0)
    sp = np.array([rng.permutation(R) for _ in range(len(samp))])
    logs = np.log(sg).sum(axis=0)

    def nll(vec, r):          # vec: S x L (or L)
        return logs[r] + (((vec - mu[:, r]) ** 2) / (2 * sg[:, r] ** 2)).sum(axis=-1)

    prev = None
    for _ in range(100):
        al = np.stack([V[s][:, sp[s]] for s in range(len(samp))])     # S x L x R
        best, bp = np.inf, perms[0]
        for p in perms:
            loss = sum(nll(al[:, :, r], p[r]).sum() for r in range(R))
            if loss < best:
                best, bp = loss, p
        for s in range(len(samp)):
            ls = [sum(nll(V[s][:, p[r]], bp[r]) for r in range(R)) for p in perms]
            sp[s] = perms[int(np.argmin(ls))]
        if prev is not None and (sp == prev).all():
            break
        prev = sp.copy()
    out = [np.mean([s[n][:, sp[i]] for i, s in enumerate(samp)], axis=0) for n in range(3)]
    return out


def bayes_cp(Y, R=3, seed=0, max_iter=500):
    hist, b, e = gibbs_nncp(Y, R, max_iter, seed)
    F = align_average(hist, b, e)
    return F, b, e


# ------------------------------------------------------------------ TF-NMF
def nmf(V, R=3, n_init=5, n_iter=400, seed=0):
    """Frobenius NMF V (F x T) ~ W H with HALS; best of n_init random starts."""
    rng = np.random.default_rng(seed)
    best = None
    s = np.sqrt(V.mean() / R)
    for _ in range(n_init):
        W = rng.random((V.shape[0], R)) * s + 1e-6
        H = rng.random((R, V.shape[1])) * s + 1e-6
        for _ in range(n_iter):
            VHt, HHt = V @ H.T, H @ H.T
            for r in range(R):
                W[:, r] = np.maximum(1e-12, W[:, r] + (VHt[:, r] - W @ HHt[:, r]) / HHt[r, r])
            WtV, WtW = W.T @ V, W.T @ W
            for r in range(R):
                H[r] = np.maximum(1e-12, H[r] + (WtV[r] - WtW[r] @ H) / WtW[r, r])
        err = np.linalg.norm(V - W @ H)
        if best is None or err < best[0]:
            best = (err, W.copy(), H.copy())
    return best[1], best[2].T
