import sys, numpy as np
sys.path.insert(0,'.')
from lib import *; import burst_detection_final as bd
from scipy.io import loadmat
foi=np.arange(5,41.)
for c in (2,14):
    m=loadmat(f'../results_tde15/control_{c:02d}_tde15_results.mat')
    Y=mtmconvol_pow(m['embedded_data'])
    keep=bd.consistent_runs([(m['freq_f'][:,:,r],m['time_f'][:,:,r],m['lag_f'][:,:,r]) for r in range(3)])
    print(f'control {c}: averaged runs {[k+1 for k in keep]}')
    for r in range(3):
        A,B,C=m['lag_f'][:,:,r],m['freq_f'][:,:,r],m['time_f'][:,:,r]
        X=np.einsum('ir,jr,kr->ijk',A,B,C); sse=((Y-X)**2).sum(); n=Y.size
        tau=n/sse; ll=0.5*n*np.log(tau/(2*np.pi))-0.5*tau*sse            # Gaussian log-likelihood at the ML noise precision
        lam=np.array([sum(D.shape[0] for D in (A,B,C))/(A[:,k].sum()+B[:,k].sum()+C[:,k].sum()) for k in range(3)])
        lp=sum(np.sum(np.log(lam[k])-lam[k]*np.r_[A[:,k],B[:,k],C[:,k]]) for k in range(3))   # exponential prior at the posterior-mean rates
        ve=1-sse/((Y-Y.mean())**2).sum()
        pk=sorted(foi[B.argmax(0)].astype(int).tolist())
        print(f'  run {r+1} {"(averaged)" if r in keep else "(other solution)"}: peaks {pk}; RMSE {np.sqrt(sse/n):.4f}; explained variance {100*ve:.3f}%; log-lik {ll:.1f}; log-lik + log-prior {ll+lp:.1f}')
