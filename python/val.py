import sys, time, numpy as np
sys.path.insert(0,'.')
from lib import *
from scipy.io import loadmat
m=loadmat('../results_tde15/control_01_tde15_results.mat')
E=m['embedded_data']; 
assert np.allclose(m['toi'].ravel(), np.round(TOI*256)/256)
t=time.time(); Y=mtmconvol_pow(E); print('spec',Y.shape,time.time()-t)
np.save('Y_c01.npy',Y)
# quick check: does Y match the MATLAB reconstruction?
lag,fr,tm=m['lag_f'][:,:,0],m['freq_f'][:,:,0],m['time_f'][:,:,0]
X=np.einsum('ir,jr,kr->ijk',lag,fr,tm)
print('corr Y vs MATLAB model fit', np.corrcoef(Y.ravel(),X.ravel())[0,1], 'scale ratio', Y.mean()/X.mean())
t=time.time(); F,b,e=bayes_cp(Y,seed=1); print('gibbs',b,e,time.time()-t)
np.save('F_c01_py.npy',np.array(F,dtype=object),allow_pickle=True)
# match components by time-factor correlation
C=np.corrcoef(F[2].T, tm.T)[:3,3:]; print(np.round(C,3))
print('python freq peaks',FOI[F[1].argmax(0)],'matlab',FOI[fr.argmax(0)])
