import sys, pickle, numpy as np
from scipy.stats import wilcoxon
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
exec(open('allbeta_real.py').read().split("A=[beta_acts")[0])
S1=pickle.load(open('surr_v.pkl','rb')); S5=pickle.load(open('surr5_v.pkl','rb'))
# single selected component at 5.9 x median: real (MATLAB runs) vs 5 surrogates (valid fits)
real=[];null=[]
for c in range(1,24):
    z,_=bd.select_beta(FOI,C[c-1]); x=z[:NA]; real.append(len(bd.epochs(x,5.9*np.median(x))[0])*60/(NA/100))
    sur=[S1[c]]+[S5[(c,k)] for k in range(1,5)]; rs=[]
    for s in sur:
        pk=FOI[s['freq'].argmax(0)]; cand=[(pk[q],q) for q in range(3) if 13<=pk[q]<=30]
        if cand:
            q=max(cand)[1]; x=s['time'][:NA,q]; rs.append(len(bd.epochs(x,5.9*np.median(x))[0])*60/(NA/100))
    null.append(np.mean(rs))
real=np.array(real);null=np.array(null)
print(f'single 5.9x: real {real.mean():.1f}, surr {null.mean():.1f}; real>surr {(real>null).sum()}/23; p={wilcoxon(real,null).pvalue:.3f}')
