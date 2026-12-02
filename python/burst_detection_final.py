"""
Final burst-detection pipeline for "Bayesian CP Tensor Decomposition Framework
for Resting-State M/EEG Burst Analysis" (Tables II and III of the paper, text numbers).

Steps
1. For each control and each of the 3 Gibbs runs, take the post-relabeling mean
   frequency factor (foi x 3) and time factor (time x 3). Select the component
   whose spectrum peaks at the highest frequency inside 13-30 Hz.
   (The frequency factor rows run 5 -> 40 Hz in stored order; the earlier MATLAB
   pipeline read this axis reversed.)
2. Control-level beta temporal factor = mean of the selected run time factors.
3. Group-level threshold (Vinding et al. 2020 style, filter-free):
   theta = median(x) * (1 + alpha), alpha = 0:0.1:5. For each alpha, correlate
   (Pearson) the number of bursts starting in each 3 s segment with the mean of
   the temporal factor in that segment (all 39 segments of the first 117 s).
   Average correlations across controls (ignoring undefined ones); the best
   alpha is used for every control.
4. Burst metrics per control at that threshold: contiguous supra-threshold
   regions (count, rate), burst duration with the half-maximum rule of Vinding
   et al. (2020) (median per control), peak
   frequency (mean over runs), waveform snippets (+/-100 ms around the minimum
   of the raw source signal near each supra-threshold peak).
5. Group summaries (mean, SD, median, Q1, Q3, min, max).

Inputs
INPUT_FORMAT = "tde15": RESULTS_DIR with the control_XX_tde15_results.mat files
               written by run_tde15_pipeline.m (15 embeddings); default ../results_tde15,
               or the RESULTS_DIR environment variable. Each file holds
               freq_f, time_f (per run), foi and embedded_data (row 1 = source signal).
INPUT_FORMAT = "legacy": the original 7-embedding results
- RESULTS_MAT: none/per_control_burst_metrics.mat   (MATLAB v7.3, read with h5py)
- RAW_DIR:     folder with control_XX_tde.mat files  (first row = source signal)

Requires: numpy, pandas, scipy (and h5py for the legacy format)
"""
import glob
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
INPUT_FORMAT = "tde15"     # "tde15" (new 15-embedding run) or "legacy" (7 embeddings)
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_tde15"))
RESULTS_MAT = os.environ.get("RESULTS_MAT", "")   # legacy 7-embedding input only
RAW_DIR = os.environ.get("RAW_DIR", "")           # legacy 7-embedding input only
OUT_DIR = "."

N_CONTROLS = 23
BETA_BAND = (13.0, 30.0)
FS_FACTOR = 100.0          # temporal factor sampling rate (0.01 s resolution)
N_ANALYSIS = 11700         # first 117 s of the temporal factor
SEG_LEN = 300              # 3 s segments at 100 Hz -> 39 segments
ALPHA_GRID = np.round(np.arange(0, 5.0001, 0.1), 1)   # theta = median*(1+alpha)
FS_RAW = 256.0
FACTOR_OFFSET_S = 0.975    # factor sample 0 <-> 0.975 s of the raw signal (15-embedding run; 0.99 s for the 7-embedding data)
HALF_WIN = 26              # +/-26 samples at 256 Hz = +/-101.6 ms
N_BOOT = 2000
SEED = 0


# ---------------------------------------------------------------- loading
def load_runs(path):
    """Return foi (n_freq,) and, per control, a list of 3 runs of
    (freq_factor [n_freq x 3], time_factor [n_time x 3])."""
    import h5py

    def orient(a, n_rows=None):
        a = np.asarray(a, dtype=float)
        if n_rows is not None:
            return a if a.shape[0] == n_rows else a.T
        return a if a.shape[0] >= a.shape[1] else a.T

    with h5py.File(path, "r") as f:
        foi = np.asarray(f["P"]["full_foi"]).ravel()
        nf = len(foi)
        summaries = f["per_control_results"]["run_level_summaries"]
        controls = []
        for ref in np.asarray(summaries).ravel():
            s = f[ref]
            runs = []
            for run_ref in np.asarray(s["aligned_means"]).ravel():
                mats = [np.asarray(f[r]) for r in np.asarray(f[run_ref]).ravel()]
                fr = next(m for m in mats if nf in m.shape)
                tm = next(m for m in mats if max(m.shape) > 1000)
                runs.append((orient(fr, nf), orient(tm)))
            controls.append(runs)
    return foi, controls


def mtmconvol_pow(data, fs=256.0, foi=np.arange(5, 41, dtype=float), toi=np.round(np.arange(1, 120.0001, 0.01), 2), cycles=5.0):
    """FieldTrip ft_freqanalysis (mtmconvol, single Hanning taper, power) for channels x samples
    with the time axis starting at 0; returns channels x foi x toi (the tensor of the paper)."""
    data = np.atleast_2d(np.asarray(data, float)); data = data - data.mean(axis=1, keepdims=True)
    idx = np.round(toi * fs).astype(int); out = np.empty((data.shape[0], len(foi), len(idx)))
    nfft = 1
    while nfft < data.shape[1] + int(round(cycles / foi.min() * fs)):
        nfft *= 2
    X = np.fft.fft(data, nfft, axis=1)
    for j, f in enumerate(foi):
        N = int(round(cycles / f * fs)); k = np.arange(1, N + 1)
        h = 0.5 * (1 - np.cos(2 * np.pi * k / (N + 1))); h /= np.linalg.norm(h)
        w = h * np.exp(1j * 2 * np.pi * f * (np.arange(N) - (N - 1) / 2.0) / fs)
        y = np.fft.ifft(X * np.fft.fft(w[::-1], nfft)[None, :], axis=1)
        out[:, j, :] = (2.0 / N) * np.abs(y[:, idx + (N - 1) - int(np.floor((N - 1) / 2.0))]) ** 2
    return out


def run_log_posterior(Y, lg, fr, tm):
    """Approximate log posterior density of a run's posterior-mean decomposition: Gaussian
    log-likelihood at the maximum-likelihood noise precision plus the exponential prior at the
    posterior-mean rates. Used to choose between structurally different solutions."""
    X = np.einsum('ir,jr,kr->ijk', lg, fr, tm); sse = float(((Y - X) ** 2).sum()); n = Y.size
    tau = n / sse; ll = 0.5 * n * np.log(tau / (2 * np.pi)) - 0.5 * tau * sse
    lp = 0.0
    for k in range(lg.shape[1]):
        v = np.r_[lg[:, k], fr[:, k], tm[:, k]]; lam = v.size / v.sum(); lp += np.sum(np.log(lam) - lam * v)
    return ll + lp


def load_tde15(results_dir, n=N_CONTROLS):
    """Read run_tde15_pipeline.m output: foi, per-control runs, raw source signals."""
    from scipy.io import loadmat
    files = sorted(glob.glob(os.path.join(results_dir, "control_*_tde15_results.mat")))[:n]
    if len(files) < n:
        raise FileNotFoundError(f"found {len(files)} result files in {results_dir}, expected {n}")
    foi, controls, raws = None, [], []
    for p in files:
        m = loadmat(p)
        foi = np.asarray(m["foi"], float).ravel()
        lg = np.asarray(m["lag_f"], float)
        fr, tm = np.asarray(m["freq_f"], float), np.asarray(m["time_f"], float)
        if fr.ndim == 2:                      # a single run is saved as 2-D
            lg, fr, tm = lg[:, :, None], fr[:, :, None], tm[:, :, None]
        Y = mtmconvol_pow(np.asarray(m["embedded_data"], float))
        controls.append([(fr[:, :, r], tm[:, :, r], lg[:, :, r], run_log_posterior(Y, lg[:, :, r], fr[:, :, r], tm[:, :, r]))
                         for r in range(fr.shape[2])])
        raws.append(np.asarray(m["embedded_data"], float)[0])
    return foi, controls, raws


def load_raw(raw_dir, n=N_CONTROLS):
    from scipy.io import loadmat
    files = sorted(glob.glob(os.path.join(raw_dir, "control_*_tde.mat")))[:n]
    return [np.asarray(loadmat(p)["embedded_data"], float)[0] for p in files]


# ---------------------------------------------------------------- step 1-2
RUN_CONGRUENCE = 0.99      # runs whose full decompositions agree at least this well are averaged


def congruence(A, B):
    """Structural agreement of two rank-R CP decompositions given as [lag, freq, time]
    factor lists: Tucker congruence of each component (product over modes of the cosine
    between unit-normalised columns), under the best joint permutation of components;
    returns the smallest component congruence."""
    import itertools
    R = A[0].shape[1]; best = -1.0
    for p in itertools.permutations(range(R)):
        c = min(np.prod([A[n][:, k] @ B[n][:, p[k]] / np.linalg.norm(A[n][:, k]) / np.linalg.norm(B[n][:, p[k]])
                         for n in range(len(A))]) for k in range(R))
        best = max(best, c)
    return best


def consistent_runs(runs):
    """Indices of the runs to average. Runs are grouped into structurally identical solutions
    (congruence >= RUN_CONGRUENCE). If they all agree, all are used. Otherwise the solution with
    the highest posterior density is kept (mean run_log_posterior of its runs, when available as
    the 4th element of each run), since CP uniqueness does not preclude local modes of the
    non-convex posterior; without scores the largest group is kept."""
    import itertools
    n = len(runs)
    if n < 2 or len(runs[0]) < 3:
        return list(range(n))
    F = [[r[2], r[0], r[1]] for r in runs]
    ok = {(i, j): congruence(F[i], F[j]) >= RUN_CONGRUENCE for i, j in itertools.combinations(range(n), 2)}
    groups, seen = [], set()
    for i in range(n):                                # connected groups of agreeing runs
        if i in seen: continue
        g, stack = [], [i]
        while stack:
            a = stack.pop()
            if a in seen: continue
            seen.add(a); g.append(a)
            stack += [b for b in range(n) if b not in seen and ok[tuple(sorted((a, b)))]]
        groups.append(sorted(g))
    if len(groups) == 1:
        return groups[0]
    if len(runs[0]) > 3:
        return max(groups, key=lambda g: np.mean([runs[k][3] for k in g]))
    return max(groups, key=len)


def select_beta(foi, runs):
    """Highest-frequency component peaking in the beta band, per run.

    Scale-invariant summary: the CP scaling is not identified by the likelihood, so the
    split of a component's amplitude between its factors can differ between runs. Each run's
    component is therefore expressed as its power time course summed over lags and
    frequencies, c_t * sum(lag factor) * sum(frequency factor), i.e. the time factor after
    normalising the lag and frequency factors to unit sum, before averaging across runs.
    Runs given as (freq, time) pairs without a lag factor are averaged as they are.
    Only runs whose full decompositions agree structurally are averaged (consistent_runs):
    relabeling cannot make structurally different decompositions equivalent."""
    keep = consistent_runs(runs)
    runs = [runs[i] for i in keep]
    z, peaks = [], []
    for run in runs:
        fr, tm = run[0], run[1]
        lg = run[2] if len(run) > 2 else None
        pk = foi[np.argmax(fr, axis=0)]
        cand = [k for k in range(fr.shape[1]) if BETA_BAND[0] <= pk[k] <= BETA_BAND[1]]
        if not cand:
            raise ValueError("no component peaks in the beta band")
        k = max(cand, key=lambda c: pk[c])
        scale = fr[:, k].sum() * (lg[:, k].sum() if lg is not None else 1.0)
        z.append(tm[:, k] * scale)
        peaks.append(pk[k])
    return np.mean(z, axis=0), np.array(peaks)


# ---------------------------------------------------------------- helpers
def epochs(x, thr):
    """Start (inclusive) and end (exclusive) indices of supra-threshold runs."""
    b = (x > thr).astype(int)
    d = np.diff(np.r_[0, b, 0])
    return np.where(d == 1)[0], np.where(d == -1)[0]


def sup_peaks(x, thr):
    """Local maxima above threshold (plateaus: first sample)."""
    return np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > thr))[0] + 1


def fwhm(x, peaks, fs=FS_FACTOR):
    """Width at half the peak height (reference 0), bounded by the minima that
    separate each peak from its neighbouring supra-threshold peaks; linear
    interpolation of the crossings (MATLAB findpeaks 'halfheight' convention)."""
    w = []
    for n, p in enumerate(peaks):
        ref = x[p] / 2
        a = peaks[n - 1] if n > 0 else 0
        b = peaks[n + 1] if n < len(peaks) - 1 else len(x) - 1
        seg = x[a:p + 1]; lb = a + int(np.where(seg == seg.min())[0][-1])
        seg = x[p:b + 1]; rb = p + int(np.where(seg == seg.min())[0][0])
        i = p
        while i >= lb and x[i] > ref:
            i -= 1
        xl = float(lb) if i < lb else i + (ref - x[i]) / (x[i + 1] - x[i])
        j = p
        while j <= rb and x[j] > ref:
            j += 1
        xr = float(rb) if j > rb else j - (ref - x[j]) / (x[j - 1] - x[j])
        w.append((xr - xl) / fs)
    return np.array(w)


def vinding_durations(x_full, x, thr, fs=FS_FACTOR):
    """Burst duration as in Vinding et al. (2020), one value per supra-threshold
    region: time between the crossings of half the region's peak value, or of the
    threshold if half the peak is above it (level = min(threshold, peak/2)).
    Crossings are linearly interpolated; x_full lets a burst near the end of the
    analysis window extend past it."""
    s, e = epochs(x, thr)
    out = []
    for a, b in zip(s, e):
        k = a + int(np.argmax(x[a:b]))
        lev = min(thr, x[k] / 2)
        l = k
        while l > 0 and x_full[l - 1] > lev:
            l -= 1
        r = k
        while r < len(x_full) - 1 and x_full[r + 1] > lev:
            r += 1
        xl = l - (x_full[l] - lev) / (x_full[l] - x_full[l - 1]) if l > 0 else float(l)
        xr = r + (x_full[r] - lev) / (x_full[r] - x_full[r + 1]) if r < len(x_full) - 1 else float(r)
        out.append((xr - xl) / fs)
    return np.array(out)


def snippets(raw, peaks):
    """Align on the raw-signal minimum within +/-HALF_WIN of each peak time."""
    centres = np.round((peaks / FS_FACTOR + FACTOR_OFFSET_S) * FS_RAW).astype(int)
    out = []
    for c in centres:
        a, b = c - HALF_WIN, c + HALF_WIN + 1
        if a < 0 or b > len(raw):
            continue
        m = a + int(np.argmin(raw[a:b]))
        if m - HALF_WIN < 0 or m + HALF_WIN + 1 > len(raw):
            continue
        out.append(raw[m - HALF_WIN:m + HALF_WIN + 1])
    return np.array(out)


# ---------------------------------------------------------------- step 3
def corr_curve(x, alphas=ALPHA_GRID):
    nseg = len(x) // SEG_LEN
    amp = x[:nseg * SEG_LEN].reshape(nseg, SEG_LEN).mean(axis=1)
    med = np.median(x)
    out = []
    for a in alphas:
        s, _ = epochs(x, med * (1 + a))
        counts = np.bincount(s // SEG_LEN, minlength=nseg)[:nseg]
        out.append(np.nan if counts.std() == 0 else np.corrcoef(counts, amp)[0, 1])
    return np.array(out)


def group_alpha(curves):
    return int(np.nanargmax(np.nanmean(curves, axis=0)))


# ---------------------------------------------------------------- main
def main():
    if INPUT_FORMAT == "tde15":
        foi, controls, raws = load_tde15(RESULTS_DIR)
    else:
        foi, controls = load_runs(RESULTS_MAT)
        raws = load_raw(RAW_DIR)

    factors, factors_full, peak_freq, run_peaks = [], [], [], []
    for runs in controls[:N_CONTROLS]:
        z, pk = select_beta(foi, runs)
        factors.append(z[:N_ANALYSIS])
        factors_full.append(z)
        peak_freq.append(pk.mean())
        run_peaks.append(pk)

    curves = np.array([corr_curve(x) for x in factors])
    k = group_alpha(curves)
    alpha = ALPHA_GRID[k]
    mean_r = np.nanmean(curves, axis=0)[k]
    n_valid = int((~np.isnan(curves[:, k])).sum())
    loo = sorted({float(ALPHA_GRID[group_alpha(np.delete(curves, i, 0))]) + 1
                  for i in range(len(curves))})
    rng = np.random.default_rng(SEED)
    boot = np.array([ALPHA_GRID[group_alpha(curves[rng.integers(0, len(curves), len(curves))])] + 1
                     for _ in range(N_BOOT)])
    print(f"Group threshold: alpha = {alpha:.1f} -> {1 + alpha:.1f} x median, "
          f"mean r = {mean_r:.3f} ({n_valid}/{len(curves)} controls)")
    print(f"Leave-one-out multipliers: {loo}; bootstrap 95% interval: "
          f"{np.quantile(boot, 0.025):.1f}-{np.quantile(boot, 0.975):.1f}")

    rows, all_dur = [], []
    for i, x in enumerate(factors):
        thr = (1 + alpha) * np.median(x)
        s, e = epochs(x, thr)
        p = sup_peaks(x, thr)
        vd = 1e3 * vinding_durations(factors_full[i], x, thr)
        all_dur.append(vd)
        rows.append(dict(
            control=f"control_{i + 1:02d}",
            threshold=thr,
            n_bursts=len(s),
            rate_per_min=len(s) * 60.0 / (N_ANALYSIS / FS_FACTOR),
            median_duration_ms=np.median(vd),          # Vinding rule (reported in the paper)
            duration_ms=1e3 * np.mean((e - s) / FS_FACTOR),   # time above threshold (not reported)
            fwhm_ms=1e3 * np.mean(fwhm(x, p)),
            peak_freq_hz=peak_freq[i],
            n_snippets=len(snippets(raws[i], p)),
            run_peak_freqs=" ".join(f"{v:g}" for v in run_peaks[i]),
        ))
    table1 = pd.DataFrame(rows)

    stats = {}
    pooled = np.concatenate(all_dur)
    print(f"Burst duration (Vinding rule), all {len(pooled)} bursts: median {np.median(pooled):.1f} ms, "
          f"95% range {np.percentile(pooled, 2.5):.1f}-{np.percentile(pooled, 97.5):.1f} ms")
    for c in ["threshold", "n_bursts", "rate_per_min", "median_duration_ms", "duration_ms", "fwhm_ms",
              "peak_freq_hz", "n_snippets"]:
        v = table1[c]
        q1, q3 = np.quantile(v, [0.25, 0.75], method="hazen")   # MATLAB quantile convention
        stats[c] = dict(mean=v.mean(), sd=v.std(), median=v.median(), q1=q1, q3=q3,
                        min=v.min(), max=v.max())
    table2 = pd.DataFrame(stats).T

    table1.to_csv(os.path.join(OUT_DIR, "burst_metrics_per_control.csv"), index=False)       # Table II
    table2.to_csv(os.path.join(OUT_DIR, "burst_metrics_group_summary.csv"))                 # Table III
    pd.set_option("display.width", 200)
    print(table1.round(3).to_string(index=False))
    print(table2.round(2).to_string())
    return table1, table2


if __name__ == "__main__":
    main()
