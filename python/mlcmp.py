import sys, numpy as np, pickle
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
_,C,_=bd.load_tde15('../results_tde15'); ML=pickle.load(open('mlcp.pkl','rb')); NA=bd.N_ANALYSIS
rc=[];same=0;nb=[];nm=[];db=[];dm=[]
for c in range(1,24):
    zb,pb=bd.select_beta(FOI,C[c-1]); F=ML[c]               # F = [lag, freq, time]
    zm,pm=bd.select_beta(FOI,[(F[1],F[2],F[0])])
    rc.append(np.corrcoef(zb,zm)[0,1]); same+=abs(pb.mean()-pm.mean())<0.5
    for z,nl,dl in [(zb,nb,db),(zm,nm,dm)]:
        x=z[:NA]; thr=4.1*np.median(x); s,_=bd.epochs(x,thr); nl.append(len(s)); dl.append(np.median(1e3*bd.vinding_durations(z,x,thr)))
print(f'corr median {np.median(rc):.4f} min {np.min(rc):.4f} (control {np.argmin(rc)+1}); same peak {same}/23')
print(f'bursts Bayesian {np.mean(nb):.1f} ML {np.mean(nm):.1f} max|diff| {np.max(np.abs(np.array(nb)-np.array(nm)))}; mean ctrl median dur Bayesian {np.mean(db):.1f} ML {np.mean(dm):.1f}')
