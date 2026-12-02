"""All-beta option on the real data: union of the events of every beta-peaked component
(scale-invariant activations, runs of the best-fitting solution), with the group multiplier
recalibrated by the criterion of the paper (segment counts of union events vs segment mean of the
summed beta activation)."""
import sys, numpy as np
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
_,C,_=bd.load_tde15('../results_tde15'); NA=bd.N_ANALYSIS; SEG=bd.SEG_LEN; G=1+bd.ALPHA_GRID
def beta_acts(runs):
    keep=bd.consistent_runs(runs); fr0=runs[keep[0]][0]; pk0=FOI[fr0.argmax(0)]; out=[]
    for p in pk0[(pk0>=13)&(pk0<=30)]:
        zs=[]
        for i in keep:
            fr,tm,lg,_=runs[i]; k=int(np.argmin(abs(FOI[fr.argmax(0)]-p))); zs.append(tm[:,k]*fr[:,k].sum()*lg[:,k].sum())
        out.append(np.mean(zs,0))
    return out
def union(acts,m):
    iv=[]
    for z in acts:
        x=z[:NA]; s,e=bd.epochs(x,m*np.median(x)); iv+=list(zip(s,e))
    iv.sort(); u=[]
    for a,b in iv:
        if u and a<=u[-1][1]: u[-1][1]=max(u[-1][1],b)
        else: u.append([a,b])
    return u
A=[beta_acts(r) for r in C]
nseg=NA//SEG; CU=[]
for acts in A:
    amp=np.sum([z[:nseg*SEG] for z in acts],0).reshape(nseg,SEG).mean(1); row=[]
    for m in G:
        cnt=np.bincount([a//SEG for a,_ in union(acts,m) if a//SEG<nseg],minlength=nseg)
        row.append(np.nan if cnt.std()==0 else np.corrcoef(cnt,amp)[0,1])
    CU.append(row)
CU=np.array(CU); k=int(np.nanargmax(np.nanmean(CU,0))); m=G[k]
rate=np.array([len(union(a,m))*60/(NA/100) for a in A]); r41=np.array([len(union(a,4.1))*60/(NA/100) for a in A])
print('controls with >=2 beta comps:',sum(len(a)>=2 for a in A),'/23')
print(f'recalibrated multiplier {m:.1f} (mean r {np.nanmean(CU,0)[k]:.3f}); rate {rate.mean():.1f}+-{rate.std(ddof=1):.1f}/min; at 4.1x: {r41.mean():.1f}+-{r41.std(ddof=1):.1f}/min')
