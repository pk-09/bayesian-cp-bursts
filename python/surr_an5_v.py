"""Real data vs 5 phase-randomised surrogates per control (full pipeline, paper selection rule)."""
import sys, glob, json, numpy as np, pickle
from scipy.io import loadmat
from scipy.stats import wilcoxon
import burst_detection_final as bd
sys.path.insert(0, '.'); from lib import FOI
S1 = pickle.load(open('surr_v.pkl', 'rb')); S5 = pickle.load(open('surr5_v.pkl', 'rb'))
FILES = sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
NA = bd.N_ANALYSIS; MULT = 4.1; MIN = NA / 100 / 60


def pick(Fr, T):
    pk = FOI[Fr.argmax(0)]; cand = [k for k in range(3) if 13 <= pk[k] <= 30]
    if not cand: return None
    return T[:, max(cand, key=lambda q: pk[q])]


def metrics(z, mult=MULT):
    x = z[:NA]; med = np.median(x); thr = mult * med
    s, e = bd.epochs(x, thr); d = 1e3 * bd.vinding_durations(z, x, thr)
    return dict(rate=len(s) / MIN, p99=np.percentile(x, 99) / med, p999=np.percentile(x, 99.9) / med,
                mx=x.max() / med, dur=np.median(d) if len(d) else np.nan)


K = ['rate', 'p99', 'p999', 'mx', 'dur']
_, CTRL, _ = bd.load_tde15('../results_tde15')
real, null, allnull, rr, rs, nsur = [], [], [], [], [], []
for c in range(1, 24):
    m = loadmat(FILES[c - 1])
    zr = bd.select_beta(FOI, CTRL[c - 1])[0]   # as in the paper (scale-invariant, best-fitting solution)
    sur = [S1[c]] + [S5[(c, k)] for k in range(1, 5)]
    zs = [pick(s['freq'], s['time']) for s in sur]; zs = [z for z in zs if z is not None]
    nsur.append(len(zs))
    mr = metrics(zr); ms = [metrics(z) for z in zs]
    real.append([mr[k] for k in K]); null.append([np.mean([q[k] for q in ms]) for k in K])
    allnull.append([[q[k] for q in ms] for k in K])
    pooled = np.concatenate([z[:NA] / np.median(z[:NA]) for z in zs]); q99 = np.percentile(pooled, 99)
    rr.append(metrics(zr, q99)['rate']); rs.append(np.mean([metrics(z, q99)['rate'] for z in zs]))
real, null = np.array(real), np.array(null)
out = dict(nsur=int(np.sum(nsur)))
for j, k in enumerate(K):
    above_all = int(sum(real[i, j] > max(allnull[i][j]) for i in range(23)))
    out[k] = dict(real=real[:, j].mean(), real_sd=real[:, j].std(ddof=1), null=null[:, j].mean(), null_sd=null[:, j].std(ddof=1),
                  n_gt=int((real[:, j] > null[:, j]).sum()), above_all=above_all, p=float(wilcoxon(real[:, j], null[:, j]).pvalue))
    print(f"{k:5s} real {out[k]['real']:7.2f}±{out[k]['real_sd']:.2f}  null {out[k]['null']:7.2f}±{out[k]['null_sd']:.2f}  "
          f"real>null-mean {out[k]['n_gt']}/23  real>all-5 {above_all}/23  p {out[k]['p']:.2g}")
rr, rs = np.array(rr), np.array(rs)
out['cal'] = dict(real=rr.mean(), real_sd=rr.std(ddof=1), null=rs.mean(), null_sd=rs.std(ddof=1),
                  n_gt=int((rr > rs).sum()), p=float(wilcoxon(rr, rs).pvalue), excess=float((rr - rs).mean()))
print('calibrated (99th pct of pooled surrogates):', {k: round(v, 3) if isinstance(v, float) else v for k, v in out['cal'].items()})
print('surrogates with beta comp:', out['nsur'], '/ 115')
json.dump(out, open('surr5_stats_v.json', 'w'), indent=1, default=float)
