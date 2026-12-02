import sys, glob, pickle, numpy as np, itertools
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
from scipy.io import loadmat
d=pickle.load(open('real_nolag2.pkl','rb')); agree=0; lim=0
for c in range(1,24):
    zs=[]
    for fr,tm,lg,b,e in d[c]:
        pk=FOI[fr.argmax(0)]; k=max([q for q in range(3) if 13<=pk[q]<=30],key=lambda q:pk[q]); zs.append(tm[:,k]); lim+=e>=500
    agree+=min(np.corrcoef(a,b)[0,1] for a,b in itertools.combinations(zs,2))>=0.999
print('no-lag: controls whose 3 beta factors agree (r>=0.999):',agree,'/23; runs reaching limit:',lim,'/69')
files=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat')); _,C,_=bd.load_tde15('../results_tde15')
B=[];E=[];sc=[];kap=[];fa=0
for c,f in enumerate(files,1):
    m=loadmat(f,variable_names=['burnin_used','final_iter']); B+=list(np.ravel(m['burnin_used'])); E+=list(np.ravel(m['final_iter']))
    runs=C[c-1]; keep=bd.consistent_runs(runs); s=[]; zs=[]
    for i in range(3):
        fr,tm,lg,_=runs[i]; pk=FOI[fr.argmax(0)]; k=max([q for q in range(3) if 13<=pk[q]<=30],key=lambda q:pk[q])
        s.append(fr[:,k].sum()*lg[:,k].sum()); zs.append(tm[:,k]*s[-1])
    sc.append(max(s)/min(s)-1)
    fa+=min(np.corrcoef(a,b)[0,1] for a,b in itertools.combinations(zs,2))>=0.999
    F=[[r[2],r[0],r[1]] for r in runs]; kap.append(min(bd.congruence(F[a],F[b]) for a,b in itertools.combinations(range(3),2)))
B=np.array(B);E=np.array(E); print('full: burn-in %d-%d median %d; final %d-%d; retained draws'%(B.min(),B.max(),np.median(B),E.min(),E.max()),np.unique(E-B+1))
print('full: controls whose 3 beta activations agree (r>=0.999):',fa,'/23')
print('scale of selected beta factor across runs (max/min-1): median %.0f%%, max %.0f%%'%(100*np.median(sc),100*max(sc)))
kap=np.array(kap); ok=[i for i in range(23) if i not in (1,13)]
print('min pairwise congruence, other 21 controls: min %.4f median %.4f; control 2 %.3f, control 14 %.3f'%(kap[ok].min(),np.median(kap[ok]),kap[1],kap[13]))
