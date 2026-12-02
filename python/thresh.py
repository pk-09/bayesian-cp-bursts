import sys, glob, json, numpy as np, pickle
import burst_detection_final as bd
sys.path.insert(0, '.')
from lib import TOI, FS
from surr import source
from scipy.io import loadmat
from scipy.signal import firwin, filtfilt, hilbert
RD = '../results_tde15'
foi, controls, raws = bd.load_tde15(RD)
Z = [bd.select_beta(foi, r)[0] for r in controls]
NA = bd.N_ANALYSIS; G = bd.ALPHA_GRID; out = {}

# (a) correlation curve and number of contributing controls
C = np.array([bd.corr_curve(z[:NA]) for z in Z])
mean_r = np.nanmean(C, 0); n_ok = (~np.isnan(C)).sum(0); k = int(np.nanargmax(mean_r))
out['curve'] = dict(mult=(1 + G).tolist(), mean_r=mean_r.tolist(), n=n_ok.tolist(), sd=np.nanstd(C, 0).tolist())
print('selected', 1 + G[k], 'mean r %.3f' % mean_r[k], '| n contributing: min %d at %.1f; all 23 for multipliers %.1f-%.1f' %
      (n_ok.min(), 1 + G[np.argmin(n_ok)], 1 + G[n_ok == 23].min(), 1 + G[n_ok == 23].max()))
print('mean r at 3.3/4.1/4.3/5.0: ', [round(mean_r[np.argmin(abs(1 + G - m))], 3) for m in (3.3, 4.1, 4.3, 5.0)],
      ' within 0.01 of max for multipliers', (1 + G[mean_r >= mean_r[k] - 0.01]).min(), '-', (1 + G[mean_r >= mean_r[k] - 0.01]).max())


# (b) rate and duration across multipliers
def metrics(z, m):
    x = z[:NA]; thr = m * np.median(x); s, e = bd.epochs(x, thr)
    return len(s) * 60 / (NA / 100), np.median(1e3 * bd.vinding_durations(z, x, thr))


grid = np.round(np.arange(2.0, 6.01, 0.1), 1); rate = []; dur = []
for m in grid:
    v = np.array([metrics(z, m) for z in Z]); rate.append(v[:, 0]); dur.append(v[:, 1])
rate, dur = np.array(rate), np.array(dur)
out['sweep'] = dict(mult=grid.tolist(), rate=rate.mean(1).tolist(), rate_sd=rate.std(1, ddof=1).tolist(),
                    dur=dur.mean(1).tolist(), dur_sd=dur.std(1, ddof=1).tolist())
for m in (3.3, 4.1, 4.3):
    i = np.argmin(abs(grid - m)); print(f'multiplier {m}: rate {rate[i].mean():.1f}±{rate[i].std(ddof=1):.1f}/min, duration {dur[i].mean():.1f}±{dur[i].std(ddof=1):.1f} ms')

# (c1) leave-one-control-out: multiplier learned on 22 controls, applied to the held-out control
lo = [];
for i in range(23):
    a = G[bd.group_alpha(np.delete(C, i, 0))]; r_g = metrics(Z[i], 1 + G[k]); r_l = metrics(Z[i], 1 + a)
    lo.append((1 + a, r_l[0] - r_g[0], r_l[1] - r_g[1]))
lo = np.array(lo)
print('LOO: multipliers', sorted(set(lo[:, 0].round(1))), '; held-out rate change max |%.2f|/min, duration change max |%.1f| ms' % (abs(lo[:, 1]).max(), abs(lo[:, 2]).max()))
out['loo'] = dict(mults=sorted(set(lo[:, 0].round(1).tolist())), drate=float(abs(lo[:, 1]).max()), ddur=float(abs(lo[:, 2]).max()))


# (c2) split recording: calibrate on the first half (segments 1-19), apply to the second half (segments 21-39)
def curve_seg(z, a0, a1):
    x = z[a0 * bd.SEG_LEN:a1 * bd.SEG_LEN]; nseg = a1 - a0
    amp = x.reshape(nseg, bd.SEG_LEN).mean(1); med = np.median(x); res = []
    for a in G:
        s, _ = bd.epochs(x, med * (1 + a)); cnt = np.bincount(s // bd.SEG_LEN, minlength=nseg)[:nseg]
        res.append(np.nan if cnt.std() == 0 else np.corrcoef(cnt, amp)[0, 1])
    return np.array(res)


C1 = np.array([curve_seg(z, 0, 19) for z in Z]); C2 = np.array([curve_seg(z, 20, 39) for z in Z])
k1, k2 = int(np.nanargmax(np.nanmean(C1, 0))), int(np.nanargmax(np.nanmean(C2, 0)))
m2 = np.nanmean(C2, 0)
print(f'split: first half selects {1 + G[k1]:.1f} (r {np.nanmean(C1, 0)[k1]:.3f}); second half own optimum {1 + G[k2]:.1f} (r {m2[k2]:.3f}); '
      f'transferred multiplier on second half: r {m2[k1]:.3f}')


def rate_half(z, m, a0, a1):
    x = z[a0 * bd.SEG_LEN:a1 * bd.SEG_LEN]; s, e = bd.epochs(x, m * np.median(x)); return len(s) * 60 / (len(x) / 100)


rt = np.array([rate_half(z, 1 + G[k1], 20, 39) for z in Z]); ro = np.array([rate_half(z, 1 + G[k2], 20, 39) for z in Z])
print(f'second-half rate with transferred vs own multiplier: {rt.mean():.1f} vs {ro.mean():.1f}/min')
out['split'] = dict(m1=float(1 + G[k1]), r1=float(np.nanmean(C1, 0)[k1]), m2=float(1 + G[k2]), r2=float(m2[k2]), r_transfer=float(m2[k1]),
                    rate_transfer=float(rt.mean()), rate_own=float(ro.mean()))

# (d) Vinding's original signal: band-pass 13-30 Hz Hilbert amplitude envelope, same procedure
B = firwin(257, [13, 30], pass_zero=False, fs=FS); NJ = np.round(TOI * FS).astype(int) + 7
files = sorted(glob.glob(RD + '/control_*_tde15_results.mat'))
E = [np.abs(hilbert(filtfilt(B, [1.0], source(loadmat(f)['embedded_data']))))[NJ] for f in files]
CE = np.array([bd.corr_curve(e[:NA]) for e in E]); ke = int(np.nanargmax(np.nanmean(CE, 0)))
print(f'Hilbert envelope: selected {1 + G[ke]:.1f} x median (mean r {np.nanmean(CE, 0)[ke]:.3f})')
ag = []; re_ = []; rf = []
for z, e in zip(Z, E):
    s1, _ = bd.epochs(z[:NA], (1 + G[k]) * np.median(z[:NA])); s2, _ = bd.epochs(e[:NA], (1 + G[ke]) * np.median(e[:NA]))
    re_.append(len(s2) / 1.95); rf.append(len(s1) / 1.95)
    a = (np.abs(s1[:, None] - s2[None, :]).min(1) <= 5).mean(); b = (np.abs(s2[:, None] - s1[None, :]).min(1) <= 5).mean()
    ag.append((a, b, 2 * a * b / (a + b)))
ag = np.array(ag)
print(f'envelope rate {np.mean(re_):.1f}/min vs factor {np.mean(rf):.1f}/min; factor events matched by envelope events {ag[:, 0].mean():.2f}, '
      f'envelope events matched by factor events {ag[:, 1].mean():.2f}, F1 {ag[:, 2].mean():.2f} (onsets within 50 ms)')
out['env'] = dict(mult=float(1 + G[ke]), r=float(np.nanmean(CE, 0)[ke]), rate_env=float(np.mean(re_)), rate_fac=float(np.mean(rf)),
                  a=float(ag[:, 0].mean()), b=float(ag[:, 1].mean()), f1=float(ag[:, 2].mean()), env_curve=np.nanmean(CE, 0).tolist())
json.dump(out, open('thresh.json', 'w'), indent=1)
