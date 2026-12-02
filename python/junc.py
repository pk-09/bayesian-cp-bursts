import sys, glob, numpy as np
from scipy.io import loadmat
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
_, CTRL, _ = bd.load_tde15('../results_tde15')
F = sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
jr, ph_all, jumpz = [], [], []
for c in range(23):
    E = loadmat(F[c], variable_names=['embedded_data'])['embedded_data']; x = np.r_[np.full(7, np.nan), E[7]]  # x[n]
    d = np.abs(np.diff(x)); d = d[~np.isnan(d)]
    b = np.arange(512, len(x)-1, 512) ; db = np.abs(x[b] - x[b-1])
    jumpz.append(np.median(db) / np.median(d))
    z = bd.select_beta(FOI, CTRL[c])[0]; xa = z[:bd.N_ANALYSIS]; thr = 4.1*np.median(xa)
    s, e = bd.epochs(xa, thr)
    pk = np.array([s0 + np.argmax(xa[s0:e0+1]) for s0, e0 in zip(s, e)])
    t = bd.FACTOR_OFFSET_S + pk/100.0
    ph_all += list(np.mod(t, 2.0))
    # fraction of bursts whose peak lies within +-0.25 s of a 2 s boundary (expected 25%)
    dist = np.abs(np.mod(t + 1, 2.0) - 1); jr.append(np.mean(dist < 0.25))
ph = np.array(ph_all)
print('median |jump at 2 s boundary| / median |step| per control:', np.round(jumpz, 2))
print('fraction of burst peaks within 0.25 s of a boundary (chance 0.25): mean %.3f, per control range %.2f-%.2f, n=%d' % (np.mean(np.array(ph_all)<0) , min(jr), max(jr), len(ph)))
dist = np.abs(np.mod(ph + 1, 2.0) - 1); print('pooled', np.mean(dist < 0.25), 'pooled within 0.1 s (chance 0.10):', np.mean(dist < 0.1))
h, _ = np.histogram(ph, bins=20, range=(0, 2)); print('histogram of peak phase (0.1 s bins):', h)
from scipy.stats import chisquare; print('chi2 uniform p =', chisquare(h).pvalue)
