import sys, glob, numpy as np, pickle
sys.path.insert(0,'.'); from lib import *
from scipy.io import loadmat
files=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
# (a) control 1: size of the prior (shrinkage) term relative to the data term in the factor conditionals
Y=np.load('Y_c01.npy')
hist,b,e=gibbs_nncp(Y,3,500,seed=1)
F=hist[e-1]
lam_post=None
# recompute lambda and tau conditional means at final sample
dims=Y.shape
lam=np.array([(1e-6+sum(dims))/(1e-6+sum(f[:,k].sum() for f in F)) for k in range(3)])
X=np.einsum('ir,jr,kr->ijk',*F); tau=(1e-6+Y.size/2)/(1e-6+0.5*((Y-X)**2).sum())
from lib import _mttkrp
for n,name in enumerate(['lag','freq','time']):
    M=_mttkrp(Y,F,n); others=[F[m] for m in range(3) if m!=n]; Gp=(others[0].T@others[0])*(others[1].T@others[1])
    ratios=[]
    for r in range(3):
        cross=F[n]@Gp[:,r]-F[n][:,r]*Gp[r,r]; data=tau*(M[:,r]-cross)
        ratios.append(lam[r]/np.median(np.abs(data)))
    print(f'mode {name}: prior term / data term (median over entries), per component: {np.round(ratios,6)}')
print('alpha_lambda post shape', 1e-6+sum(dims), ' alpha_tau post shape', 1e-6+Y.size/2)
