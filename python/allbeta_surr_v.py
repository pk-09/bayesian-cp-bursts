import sys, pickle, numpy as np
from scipy.stats import wilcoxon
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
exec(open('allbeta_real.py').read().split("A=[beta_acts")[0])
S1=pickle.load(open('surr_v.pkl','rb')); S5=pickle.load(open('surr5_v.pkl','rb'))
A=[beta_acts(r) for r in C]
for m in (4.1,5.9):
    real=[];null=[]
    for c in range(1,24):
        sur=[S1[c]]+[S5[(c,k)] for k in range(1,5)]; rs=[]
        for s in sur:
            pk=FOI[s['freq'].argmax(0)]; acts=[s['time'][:,q] for q in range(3) if 13<=pk[q]<=30]
            if acts: rs.append(len(union(acts,m))*60/(NA/100))
        real.append(len(union(A[c-1],m))*60/(NA/100)); null.append(np.mean(rs))
    real=np.array(real);null=np.array(null)
    print(f'{m}x: real {real.mean():.1f}+-{real.std(ddof=1):.1f}, surrogates {null.mean():.1f}+-{null.std(ddof=1):.1f}/min; real>surr in {(real>null).sum()}/23; Wilcoxon p={wilcoxon(real,null).pvalue:.3g}')
