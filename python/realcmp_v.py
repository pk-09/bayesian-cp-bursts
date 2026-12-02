import glob
import sys, numpy as np, pickle, glob
import burst_detection_final as bd
from scipy.io import loadmat
bd.FACTOR_OFFSET_S=0.975
R={**pickle.load(open('real_0.pkl','rb')),**pickle.load(open('real_1.pkl','rb'))}; N2=pickle.load(open('real_nolag2_v.pkl','rb'))
foi,controls,raws=bd.load_tde15('../results_tde15')
meth={'full':[], 'nolag':[], 'nmf':[]}
for c in range(1,24):
    meth['full'].append(controls[c-1])
    Yn=bd.mtmconvol_pow(loadmat(sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))[c-1])['embedded_data'][7:8])
    meth['nolag'].append([(fr,tm,lg,bd.run_log_posterior(Yn,lg,fr,tm)) for fr,tm,lg,b,e in N2[c]])
    W,H=R[c]['nmf']; meth['nmf'].append([(W,H)])
def analyse(name, ctrls):
    fac,full,pf=[],[],[]
    for runs in ctrls:
        z,pk=bd.select_beta(foi,runs); fac.append(z[:bd.N_ANALYSIS]); full.append(z); pf.append(pk.mean())
    curves=np.array([bd.corr_curve(x) for x in fac]); k=bd.group_alpha(curves); a=bd.ALPHA_GRID[k]
    rows=[]
    for i,x in enumerate(fac):
        thr=(1+a)*np.median(x); s,e=bd.epochs(x,thr)
        vd=1e3*bd.vinding_durations(full[i],x,thr)
        rows.append(dict(n=len(s),dur=np.median(vd) if len(vd) else np.nan,pf=pf[i],on=s,mult=1+a))
    return dict(fac=fac,rows=rows,mult=1+a,r=np.nanmean(curves,0)[k])
A={m:analyse(m,v) for m,v in meth.items()}
pickle.dump(A,open('realcmp_v.pkl','wb'))
def match(on1,on2,tol=5):   # onsets within +-50 ms
    if len(on1)==0 or len(on2)==0: return 0,0
    d=np.abs(on1[:,None]-on2[None,:]).min(1); d2=np.abs(on2[:,None]-on1[None,:]).min(1)
    return (d<=tol).mean(), (d2<=tol).mean()
for m in ['nolag','nmf']:
    print(f'== {m} vs full ==  group multiplier {A[m]["mult"]:.1f} (full {A["full"]["mult"]:.1f}), mean r {A[m]["r"]:.2f} (full {A["full"]["r"]:.2f})')
    rc=[np.corrcoef(A[m]['fac'][i],A['full']['fac'][i])[0,1] for i in range(23)]
    n1=np.array([r['n'] for r in A['full']['rows']]); n2=np.array([r['n'] for r in A[m]['rows']])
    d1=np.array([r['dur'] for r in A['full']['rows']]); d2=np.array([r['dur'] for r in A[m]['rows']])
    p1=np.array([r['pf'] for r in A['full']['rows']]); p2=np.array([r['pf'] for r in A[m]['rows']])
    mt=np.array([match(A['full']['rows'][i]['on'],A[m]['rows'][i]['on']) for i in range(23)])
    print(f' beta time-factor corr with full: median {np.median(rc):.3f} (min {np.min(rc):.3f})')
    print(f' bursts: full {n1.mean():.1f}+-{n1.std(ddof=1):.1f}, {m} {n2.mean():.1f}+-{n2.std(ddof=1):.1f}, across-control r {np.corrcoef(n1,n2)[0,1]:.3f}')
    print(f' median duration ms: full {np.mean(d1):.1f}, {m} {np.nanmean(d2):.1f}, r {np.corrcoef(d1,d2)[0,1]:.3f}, paired diff {np.nanmean(d2-d1):.1f}')
    print(f' peak freq: identical in {np.mean(np.abs(p1-p2)<0.5)*23:.0f}/23, mean |diff| {np.mean(np.abs(p1-p2)):.2f} Hz')
    print(f' onset agreement +-50ms: full bursts found by {m} {np.mean(mt[:,0]):.3f}, {m} bursts found by full {np.mean(mt[:,1]):.3f}')
# same multiplier as full applied to the others
for m in ['nolag','nmf']:
    ns=[];mt=[]
    for i,x in enumerate(A[m]['fac']):
        thr=A['full']['mult']*np.median(x); s,e=bd.epochs(x,thr); ns.append(len(s)); mt.append(match(A['full']['rows'][i]['on'],s))
    print(m,'with the full-method multiplier: bursts',np.mean(ns).round(1),'onset agreement',np.mean(mt,0).round(3))
