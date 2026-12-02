import pickle, glob, numpy as np, sys
sys.path.insert(0, '../python'); import burst_detection_final as bd
FOI=np.arange(5,41); D={}
for c in range(1,24):
    D[c]=[pickle.load(open(f'out/c{c:02d}_r{r}.pkl','rb')) for r in (1,2,3)]
def zmetric(z):
    N=bd.N_ANALYSIS; x=z[:N].astype(float); thr=4.1*np.median(x); s,e=bd.epochs(x,thr)
    vd=1e3*bd.vinding_durations(z.astype(float),x,thr); return len(s)/(N/6000), np.median(vd)
rows=[]; att_extra=0
for c in range(1,24):
    R=D[c]; att_extra+=sum(len(d['attempts'])-1 for d in R)
    runs=[(d['freq_mean'],d['z_mean'],d['lag_mean']) for d in R]
    keep=bd.consistent_runs(runs)
    pk=[d['peaks'][d['kb']] for d in R]
    M=np.concatenate([R[i]['metrics'][R[i]['metrics'][:,4]==0] for i in keep])   # post-stop draws, agreeing runs
    S=np.concatenate([R[i]['metrics'][R[i]['metrics'][:,4]==1] for i in keep])   # paper window draws
    # paper-style estimate: mean of the b..e activation over kept runs
    zs=np.mean([R[i]['z_short'][:,R[i]['kb']] for i in keep],0); ps=zmetric(zs)
    zl=np.mean([R[i]['z_mean'][:,R[i]['kb']] for i in keep],0); pl=zmetric(zl)
    q=lambda x: np.nanpercentile(x,[2.5,50,97.5])
    rows.append(dict(c=c,keep=keep,pk=pk,rate=q(M[:,1]),dur=q(M[:,2]),amp=q(M[:,3]),pf=np.unique(M[:,0],return_counts=True),
        short=ps,longmean=pl,ess=[d['ess'] for d in R],stop=[d['stop'] for d in R],corr=np.corrcoef(zs,zl)[0,1],
        zsd=np.median(np.mean([R[i]['z_sd'][:bd.N_ANALYSIS,R[i]['kb']]/np.maximum(R[i]['z_mean'][:bd.N_ANALYSIS,R[i]['kb']],1e-12) for i in keep],0))))
print('extra reruns',att_extra)
for r in rows:
    pf=', '.join(f'{int(a)}:{b}' for a,b in zip(*r['pf']))
    print(f"c{r['c']:02d} keep{r['keep']} pk{r['pk']} rate {r['rate'][1]:.1f}[{r['rate'][0]:.1f},{r['rate'][2]:.1f}] short {r['short'][0]:.1f} postmean {r['longmean'][0]:.1f} | dur {r['dur'][1]:.0f}[{r['dur'][0]:.0f},{r['dur'][2]:.0f}] short {r['short'][1]:.0f} | amp {r['amp'][1]:.2f}[{r['amp'][0]:.2f},{r['amp'][2]:.2f}] | pf {pf} | corr {r['corr']:.4f} | relsd {r['zsd']:.3f} | essrate {[round(e['rate']) for e in r['ess']]} essdur {[round(e['dur']) for e in r['ess']]}")
rate_med=np.array([r['rate'][1] for r in rows]); w=np.array([r['rate'][2]-r['rate'][0] for r in rows])
dur_med=np.array([r['dur'][1] for r in rows]); wd=np.array([r['dur'][2]-r['dur'][0] for r in rows])
sh=np.array([r['short'][0] for r in rows]); shd=np.array([r['short'][1] for r in rows])
print('between-control SD rate',rate_med.std(ddof=1).round(2),'median 95% CI width',np.median(w).round(2),'max',w.max().round(2))
print('between-control SD dur',dur_med.std(ddof=1).round(1),'median CI width',np.median(wd).round(1),'max',wd.max().round(1))
inside=np.mean([(r['rate'][0]<=r['short'][0]<=r['rate'][2]) for r in rows]); insided=np.mean([(r['dur'][0]<=r['short'][1]<=r['dur'][2]) for r in rows])
print('short-window rate inside long CI',inside, 'dur',insided)
print('short vs long mean rate abs diff median',np.median(np.abs(sh-np.array([r['longmean'][0] for r in rows]))).round(2))
print('corr z short vs long mean: median',np.median([r['corr'] for r in rows]).round(5),'min',min(r['corr'] for r in rows).round(4))
pickle.dump(rows,open('summary.pkl','wb'))
