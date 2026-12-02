import sys, numpy as np, pickle
sys.path.insert(0,'.'); from lib import FOI
S=pickle.load(open('sens_v.pkl','rb'))
def beta(F):
    pk=FOI[F[1].argmax(0)]; cand=[k for k in range(3) if 13<=pk[k]<=30]; k=max(cand,key=lambda q:pk[q]); return k
rb=[];sh=[]
for c in range(1,24):
    b=S[(c,'base')]; r=S[(c,'sqrt')]; kb=beta(b['F']); zb=b['F'][2][:,kb]
    rs=[np.corrcoef(zb,r['F'][2][:,k]**2)[0,1] for k in range(3)]; rb.append(max(rs))
    sh.append(abs(FOI[b['F'][1][:,kb].argmax()]-FOI[r['F'][1][:,int(np.argmax(rs))].argmax()]))
print('best-matching median r %.2f min %.2f; peak shift median %.1f max %.1f'%(np.median(rb),np.min(rb),np.median(sh),np.max(sh)))
