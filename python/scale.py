import sys, glob, numpy as np, pickle
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import *
from scipy.io import loadmat
files=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
foi=np.arange(5,41.)
# ---- across runs
ratio=[]; rr=[]; nb_old=[]; nb_new=[]; d_old=[]; d_new=[]; w=[]
for p in files:
    m=loadmat(p); zs=[]; zn=[]
    for r in range(3):
        L,Fr,T=m['lag_f'][:,:,r],m['freq_f'][:,:,r],m['time_f'][:,:,r]
        pk=foi[Fr.argmax(0)]; cand=[k for k in range(3) if 13<=pk[k]<=30]; k=max(cand,key=lambda q:pk[q])
        zs.append(T[:,k]); zn.append(T[:,k]*L[:,k].sum()*Fr[:,k].sum())   # component power summed over lags and freqs
    s=np.array([z.mean() for z in zs]); ratio.append(s.max()/s.min())
    w.append((s/s.sum()).max())
    old=np.mean(zs,0); new=np.mean(zn,0); rr.append(np.corrcoef(old,new)[0,1])
    for z,nl,dl in [(old,nb_old,d_old),(new,nb_new,d_new)]:
        x=z[:bd.N_ANALYSIS]; thr=4.1*np.median(x); s_,e_=bd.epochs(x,thr); nl.append(len(s_)); dl.append(np.median(1e3*bd.vinding_durations(z,x,thr)))
ratio=np.array(ratio)
print('across runs: max/min scale of selected temporal factor: median %.3f, max %.3f; controls with >5%% difference: %d/23'%(np.median(ratio),ratio.max(),np.sum(ratio>1.05)))
print('largest single-run weight in the average: median %.3f, max %.3f (equal weighting = 0.333)'%(np.median(w),np.max(w)))
print('raw-average vs scale-invariant average: corr median %.6f min %.4f; bursts %.1f vs %.1f (max |diff| %d); duration %.1f vs %.1f'%(np.median(rr),np.min(rr),np.mean(nb_old),np.mean(nb_new),np.max(np.abs(np.array(nb_old)-np.array(nb_new))),np.mean(d_old),np.mean(d_new)))
# ---- within run (control 1, Python sampler): scale of draws
Y=np.load('Y_c01.npy'); hist,b,e=gibbs_nncp(Y,3,500,seed=1); samp=hist[b-1:e]
F=align_average(hist,b,e)
sums=np.array([[s[n].sum(0) for n in range(3)] for s in samp])   # draws x mode x comp
cv=sums.std(0,ddof=1)/sums.mean(0)
print('within run (control 1, %d draws): CV of factor scale per mode (lag,freq,time) x comp:\n'%len(samp),np.round(cv,4))
recon=np.array([s[2]*s[0].sum(0)*s[1].sum(0) for s in samp])   # scale-invariant time course per draw
cm=np.mean([s[2] for s in samp],0); rm=recon.mean(0)
print('posterior mean of raw time factor vs of scale-invariant time course: corr per comp', np.round([np.corrcoef(cm[:,k],rm[:,k])[0,1] for k in range(3)],6))
