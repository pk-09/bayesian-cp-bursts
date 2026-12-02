"""Group metrics of the all-beta alternative on the real data (multiplier 5.9, recalibrated):
union of supra-threshold events of every beta-peaked component; each merged event's duration
spans the half-maximum intervals (rule of the paper) of its member events."""
import sys, numpy as np
exec(open('allbeta_real.py').read().split("A=[beta_acts")[0])
def hm_interval(xf,x,a,b,thr):
    k=a+int(np.argmax(x[a:b])); lev=min(thr,x[k]/2); l=k
    while l>0 and xf[l-1]>lev: l-=1
    r=k
    while r<len(xf)-1 and xf[r+1]>lev: r+=1
    xl=l-(xf[l]-lev)/(xf[l]-xf[l-1]) if l>0 else float(l)
    xr=r+(xf[r]-lev)/(xf[r]-xf[r+1]) if r<len(xf)-1 else float(r)
    return xl,xr
A=[beta_acts(r) for r in C]
M=5.9; rows=[]
for acts in A:
    ev=[]
    for z in acts:
        x=z[:NA]; thr=M*np.median(x); s,e=bd.epochs(x,thr)
        for a,b in zip(s,e): ev.append([a,b,*hm_interval(z,x,a,b,thr)])
    ev.sort(); U=[]
    for a,b,l,r in ev:
        if U and a<=U[-1][1]: U[-1][1]=max(U[-1][1],b); U[-1][2]=min(U[-1][2],l); U[-1][3]=max(U[-1][3],r)
        else: U.append([a,b,l,r])
    d=np.array([(r-l)/100*1e3 for a,b,l,r in U])
    rows.append((len(U),len(U)*60/(NA/100),np.median(d),len(acts),d))
n=np.array([r[0] for r in rows]); rt=np.array([r[1] for r in rows]); md=np.array([r[2] for r in rows]); nc=np.array([r[3] for r in rows])
alld=np.concatenate([r[4] for r in rows])
q=lambda v: f"mean {v.mean():.2f} sd {v.std(ddof=1):.2f} median {np.median(v):.2f} q1 {np.percentile(v,25):.2f} q3 {np.percentile(v,75):.2f} min {v.min():.2f} max {v.max():.2f}"
print('beta comps per control', np.bincount(nc))
print('bursts per control', q(n)); print('rate /min', q(rt)); print('median duration ms', q(md)); print('pooled median duration', round(np.median(alld),1), 'n', len(alld))
