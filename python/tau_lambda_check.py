# tau per control from diagnostic chains (first 13 post-burn-in draws), lambda from MATLAB posterior-mean factors
import pickle,glob,numpy as np
from scipy.io import loadmat
t=[np.mean([np.mean(pickle.load(open(f'diag_parts_all/{c}_{r}.pkl','rb'))['scal']['tau'][:13]) for r in (1,2,3)]) for c in range(1,24)]
print('tau median %.4f range %.4f-%.4f; control 2 %.4f (RMSE %.2f), control 14 %.4f (RMSE %.2f)'%(np.median(t),min(t),max(t),t[1],t[1]**-.5,t[13],t[13]**-.5))
lam=[]
for f in sorted(glob.glob('../results_tde15/control_*_tde15_results.mat')):
    m=loadmat(f); L,F,T=m['lag_f'],m['freq_f'],m['time_f']; lam+=list((L.shape[0]+F.shape[0]+T.shape[0])/(L.sum(0)+F.sum(0)+T.sum(0)).ravel())
print('lambda (approx. conditional mean) median %.2f range %.2f-%.2f'%(np.median(lam),min(lam),max(lam)))
