import sys, glob, itertools, numpy as np, pickle
import burst_detection_final as bd
from scipy.io import loadmat
files=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat')); foi=np.arange(5,41.)
def sel(m,r):
    L,Fr,T=m['lag_f'][:,:,r],m['freq_f'][:,:,r],m['time_f'][:,:,r]; pk=foi[Fr.argmax(0)]
    k=max([q for q in range(3) if 13<=pk[q]<=30],key=lambda q:pk[q])
    return Fr[:,k]/Fr[:,k].sum(), T[:,k]*L[:,k].sum()*Fr[:,k].sum(), pk[k]
def events(z):
    x=z[:bd.N_ANALYSIS]; thr=4.1*np.median(x); s,e=bd.epochs(x,thr); return s,e,x>thr
def f1(s1,s2,tol=5):
    if len(s1)==0 or len(s2)==0: return np.nan
    a=(np.abs(s1[:,None]-s2[None,:]).min(1)<=tol).mean(); b=(np.abs(s2[:,None]-s1[None,:]).min(1)<=tol).mean()
    return 2*a*b/(a+b) if a+b else 0
_,CTRL,_=bd.load_tde15('../results_tde15')
rows=[]
for c,p in enumerate(files,1):
    m=loadmat(p); S=[sel(m,r) for r in range(3)]; ev=[events(s[1]) for s in S]
    keep=bd.consistent_runs(CTRL[c-1])
    for i,j in itertools.combinations(range(3),2):
        rows.append(dict(c=c,i=i,j=j,kept=(i in keep and j in keep),
            spec=np.corrcoef(S[i][0],S[j][0])[0,1], samepk=S[i][2]==S[j][2], temp=np.corrcoef(S[i][1],S[j][1])[0,1],
            f1=f1(ev[i][0],ev[j][0]), jac=(ev[i][2]&ev[j][2]).sum()/(ev[i][2]|ev[j][2]).sum(), dn=abs(len(ev[i][0])-len(ev[j][0]))))
import pandas as pd
d=pd.DataFrame(rows)
for lab,q in [('all run pairs',d),('pairs of averaged runs',d[d.kept])]:
    print(f'{lab} (n={len(q)}): spectral r median {q.spec.median():.4f} min {q.spec.min():.3f}; same peak {q.samepk.mean():.1%}; '
          f'temporal r median {q.temp.median():.4f} min {q.temp.min():.3f}; event onset F1 median {q.f1.median():.3f} min {q.f1.min():.3f}; '
          f'Jaccard median {q.jac.median():.3f} min {q.jac.min():.3f}; |diff in burst count| median {q.dn.median():.0f} max {q.dn.max():.0f}')
pc=d[d.kept].groupby('c')[['spec','temp','f1','jac']].min()
print('per control (worst averaged pair): F1<0.95 in',(pc.f1<0.95).sum(),'controls; temporal r<0.99 in',(pc.temp<0.99).sum())
print(pc.sort_values('f1').head(4).round(4))
pickle.dump(d,open('agree.pkl','wb'))
