import sys, pickle, itertools, numpy as np
sys.path.insert(0, '../python'); import burst_detection_final as bd
from scipy.io import loadmat
FOI = np.arange(5, 41)
R = {cd: pickle.load(open(f'repl_{cd}.pkl', 'rb')) for cd in ('L', 'U', 'N')}
A = pickle.load(open('../python/realcmp_v.pkl', 'rb')); full_mat = A['full']['fac']
res = {}
for cd in ('L', 'U', 'N'):
    first_bad = 0; reruns = 0; never = 0; b1 = []; agree = 0; z_all = []; rate = []; pkf = []
    for c in range(1, 24):
        runs = []
        for r in (1, 2, 3):
            d = R[cd][(cd, c, r)]; att = d['attempts']
            first_bad += att[0][2] >= 500; reruns += len(att) - 1; never += not d['valid']; b1.append(att[0][1])
            lg, fr, tm = d['F']; runs.append((fr, tm, lg))
        keep = bd.consistent_runs(runs); agree += len(keep) == 3
        z, pk = bd.select_beta(FOI, runs); z = z[:bd.N_ANALYSIS]; z_all.append(z); pkf.append(pk.mean())
        rate.append(len(bd.epochs(z, 4.1 * np.median(z))[0]) / (bd.N_ANALYSIS / 6000))
    res[cd] = dict(z=z_all, pk=np.array(pkf), rate=np.array(rate))
    print(f'{cd}: first attempts invalid {first_bad}/69, reruns {reruns}, still invalid after 10 reruns {never}; first-attempt burn-in median {np.median(b1):.0f}; '
          f'all 3 runs agree (kappa>=0.99) in {agree}/23 controls; burst rate {np.mean(rate):.1f} +- {np.std(rate, ddof=1):.1f}/min; peak freq mean {np.mean(pkf):.1f} Hz')
cor = lambda a, b: np.median([np.corrcoef(x, y)[0, 1] for x, y in zip(a, b)])
print('median corr of beta activation: U vs N %.3f, U vs L %.3f, L vs N %.3f, L vs MATLAB full %.3f, U vs MATLAB full %.3f' % (
    cor(res['U']['z'], res['N']['z']), cor(res['U']['z'], res['L']['z']), cor(res['L']['z'], res['N']['z']), cor(res['L']['z'], full_mat), cor(res['U']['z'], full_mat)))
# smoothness: lag-1 autocorrelation of the activation (higher = smoother)
ac = lambda Z: np.median([np.corrcoef(z[:-1], z[1:])[0, 1] for z in Z])
print('lag-1 autocorrelation of activation (smoothness): L %.3f, U %.3f, N %.3f' % (ac(res['L']['z']), ac(res['U']['z']), ac(res['N']['z'])))
print('same peak frequency as L: U %d/23, N %d/23' % ((res['U']['pk'] == res['L']['pk']).sum(), (res['N']['pk'] == res['L']['pk']).sum()))
print('--- paper criterion: beta temporal factors of all three runs correlate with rho >= 0.999 (Table IV)')
for cd in ('L', 'U', 'N'):
    n999 = 0; mins = []
    for c in range(1, 24):
        zs = []
        for r in (1, 2, 3):
            lg, fr, tm = R[cd][(cd, c, r)]['F']; pk = FOI[fr.argmax(0)]
            k = max([q for q in range(3) if 13 <= pk[q] <= 30], key=lambda q: pk[q])
            zs.append(tm[:bd.N_ANALYSIS, k] * fr[:, k].sum() * lg[:, k].sum())
        m = min(np.corrcoef(zs[i], zs[j])[0, 1] for i, j in ((0, 1), (0, 2), (1, 2))); mins.append(m); n999 += m >= 0.999
    print(f'{cd}: {n999}/23 controls with all pairs rho >= 0.999; median of the minimum pairwise rho {np.median(mins):.4f} (min {np.min(mins):.3f})')
