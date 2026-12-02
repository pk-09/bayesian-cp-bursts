import sys, numpy as np
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
_,C,_=bd.load_tde15('../results_tde15'); NA=bd.N_ANALYSIS; MIN=NA/100/60
def zcomp(runs,k_of):   # scale-invariant activation of a chosen component, averaged over the runs used
    keep=bd.consistent_runs(runs); zs=[]
    for i in keep:
        fr,tm,lg,_=runs[i]; k=k_of(fr)
        if k is None: return None
        zs.append(tm[:,k]*fr[:,k].sum()*lg[:,k].sum())
    return np.mean(zs,0)
nb=[];r_sel=[];r_union=[];r_add=[]
for runs in C:
    fr0=runs[bd.consistent_runs(runs)[0]][0]; pk=FOI[fr0.argmax(0)]
    beta=[k for k in range(3) if 13<=pk[k]<=30]; nb.append(len(beta))
    ivs=[]; 
    for k in beta:
        # identify the same component in every run by its peak frequency
        z=zcomp(runs,lambda fr,p=pk[k]: int(np.argmin(abs(FOI[fr.argmax(0)]-p))))
        x=z[:NA]; s,e=bd.epochs(x,4.1*np.median(x)); ivs.append((pk[k],list(zip(s,e))))
    sel=max(ivs,key=lambda q:q[0]); r_sel.append(len(sel[1])/MIN)
    allv=sorted([iv for _,L in ivs for iv in L]); merged=[]
    for a,b in allv:
        if merged and a<=merged[-1][1]: merged[-1][1]=max(merged[-1][1],b)
        else: merged.append([a,b])
    r_union.append(len(merged)/MIN)
nb=np.array(nb); r_sel=np.array(r_sel); r_union=np.array(r_union)
print('beta components per control:',np.bincount(nb), '-> controls with >=2:',(nb>=2).sum())
print(f'selected only: {r_sel.mean():.1f}+-{r_sel.std(ddof=1):.1f}/min; all beta comps (union, overlapping merged): {r_union.mean():.1f}+-{r_union.std(ddof=1):.1f}/min')
m=nb>=2; print(f'in the {m.sum()} controls with >=2 beta comps: {r_sel[m].mean():.1f} -> {r_union[m].mean():.1f}/min')
