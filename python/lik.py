import sys, numpy as np
sys.path.insert(0,'.'); from lib import *
from scipy.io import loadmat
Y=np.load('Y_c01.npy'); m=loadmat('../results_tde15/control_01_tde15_results.mat')
F=[m['lag_f'][:,:,0],m['freq_f'][:,:,0],m['time_f'][:,:,0]]
X=np.einsum('ir,jr,kr->ijk',*F); E=Y-X
# 1. heteroscedasticity: residual SD vs fitted value (binned by fitted-value deciles)
x=X[7].ravel(); e=E[7].ravel()
q=np.quantile(x,np.linspace(0,1,11)); mids=[];sds=[]
for a,b in zip(q[:-1],q[1:]):
    k=(x>=a)&(x<b); mids.append(x[k].mean()); sds.append(e[k].std())
slope=np.polyfit(np.log(mids),np.log(sds),1)[0]
print('residual SD by fitted decile (ratio top/bottom): %.1f ; log-log slope SD~mean^%.2f'%(sds[-1]/sds[0],slope))
from scipy.stats import skew
print('skewness of power entries %.1f, of residuals %.1f; sqrt-power skew %.1f; log-power skew %.1f'%(skew(Y[7].ravel()),skew(e),skew(np.sqrt(Y[7]).ravel()),skew(np.log(Y[7]).ravel())))
# fraction of total squared data explained by top 10% of entries
y=Y[7].ravel(); ys=np.sort(y**2)[::-1]; print('top 10%% of entries carry %.0f%% of the sum of squares'%(100*ys[:len(ys)//10].sum()/ys.sum()))
# power by frequency: weight of low frequencies
pf=(Y[7]**2).sum(1); print('share of sum of squares at 5-12 Hz: %.0f%%, 13-30 Hz: %.0f%%'%(100*pf[:8].sum()/pf.sum(),100*pf[8:26].sum()/pf.sum()))
# 2. dependence: residual autocorrelation along time and frequency, lag slices
def tau_int(acf):
    s=1.0
    for v in acf[1:]:
        if v<=0.05: break
        s+=2*v
    return s
R=E[7]
acft=np.array([np.mean([np.corrcoef(R[f,:-l],R[f,l:])[0,1] for f in range(36)]) if l else 1 for l in range(0,80)])
acff=np.array([np.mean([np.corrcoef(R[:-l,t],R[l:,t])[0,1] for t in range(0,11901,7)]) if l else 1 for l in range(0,20)])
tt,tf=tau_int(acft),tau_int(acff)
rl=np.corrcoef(E[0].ravel(),E[14].ravel())[0,1]; rl1=np.corrcoef(E[7].ravel(),E[8].ravel())[0,1]
print('residual corr between lag slices: adjacent %.3f, outermost %.3f'%(rl1,rl))
print('integrated autocorrelation: time %.1f samples (%.0f ms), frequency %.1f bins'%(tt,tt*10,tf))
n=Y.size; ess=n/(15*tt*tf)
print('entries %d -> effective independent ~ %.0f (overcount factor ~%.0f, posterior SD too narrow by ~%.0fx)'%(n,ess,n/ess,np.sqrt(n/ess)))
