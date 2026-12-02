import pickle, numpy as np, sys
sys.path.insert(0, '../python'); import burst_detection_final as bd
sys.path.insert(0,'.'); from long_chains import tensor
rows=pickle.load(open('summary.pkl','rb'))
T1=dict(rate=[58.5,35.9,59.0,30.8,50.8,35.4,47.2,35.4,38.5,35.4,30.3,53.8,58.5,22.6,44.1,34.9,24.6,46.2,8.7,51.3,53.8,23.1,49.7],
 dur=[106.7,122.6,126.2,128.7,105.0,133.1,132.5,118.8,122.2,145.3,152.3,133.6,123.6,111.9,117.0,117.3,168.1,117.5,150.4,138.8,111.3,154.5,118.4],
 pf=[24,26,21,22,27,23,19,24,20,23,27,22,22,27,27,23,17,25,17,23,22,17,24])
ir=[r['rate'][0]<=T1['rate'][i]<=r['rate'][2] for i,r in enumerate(rows)]
idd=[r['dur'][0]<=T1['dur'][i]<=r['dur'][2] for i,r in enumerate(rows)]
pfm=[T1['pf'][i] in r['pf'][0] for i,r in enumerate(rows)]
print('Table II rate in CI',sum(ir),[i+1 for i,x in enumerate(ir) if not x]); print('dur in CI',sum(idd),[i+1 for i,x in enumerate(idd) if not x]); print('pf match',sum(pfm))
# distance of table I to CI for those outside
for i,r in enumerate(rows):
    if not ir[i] or not idd[i]: print(i+1,'rate',T1['rate'][i],r['rate'].round(1),'dur',T1['dur'][i],r['dur'].round(0),'short',np.round(r['short'],1))
# log posterior of groups in c11, c14
for c in (11,14):
    Y=tensor(c); D=[pickle.load(open(f'out/c{c:02d}_r{r}.pkl','rb')) for r in (1,2,3)]
    print(c,[round(bd.run_log_posterior(Y,d['lag_mean'],d['freq_mean'],d['z_mean']/ (d['lag_mean'].sum(0)*d['freq_mean'].sum(0))),0) for d in D], [d['peaks'][d['kb']] for d in D])
# block bootstrap of rate from the posterior-mean activation (3 s segments)
rng=np.random.default_rng(0); W=[]; Wd=[]
for i,r in enumerate(rows):
    c=r['c']; D=[pickle.load(open(f'out/c{c:02d}_r{k}.pkl','rb')) for k in (1,2,3)]
    z=np.mean([D[k]['z_mean'][:,D[k]['kb']] for k in r['keep']],0).astype(float); x=z[:bd.N_ANALYSIS]; thr=4.1*np.median(x)
    s,e=bd.epochs(x,thr); vd=1e3*bd.vinding_durations(z,x,thr); seg=(s//300)
    nseg=bd.N_ANALYSIS//300; cnt=np.bincount(seg,minlength=nseg)[:nseg]
    bs=[cnt[rng.integers(0,nseg,nseg)].sum()/(nseg*3/60) for _ in range(2000)]
    bsd=[]
    for _ in range(1000):
        pick=rng.integers(0,nseg,nseg); m=np.concatenate([vd[seg==k] for k in pick if (seg==k).any()]); bsd.append(np.median(m))
    W.append(np.diff(np.percentile(bs,[2.5,97.5]))[0]); Wd.append(np.diff(np.percentile(bsd,[2.5,97.5]))[0])
print('bootstrap 95% width rate median',np.median(W).round(1),'range',np.min(W).round(1),np.max(W).round(1))
print('bootstrap 95% width dur median',np.median(Wd).round(1),'range',np.min(Wd).round(1),np.max(Wd).round(1))
w=np.array([r['rate'][2]-r['rate'][0] for r in rows]); wd=np.array([r['dur'][2]-r['dur'][0] for r in rows])
print('posterior width rate median/range',np.median(w).round(1),w.min().round(1),w.max().round(1),' dur',np.median(wd).round(1),wd.min().round(1),wd.max().round(1))
print('ratio rate',np.median(np.array(W)/w).round(1),'dur',np.median(np.array(Wd)/wd).round(1))
pm=np.array([r['rate'][1] for r in rows]); pl=np.array([r['longmean'][0] for r in rows]); print('per-draw median minus plug-in: median',np.median(pm-pl).round(2),'range',(pm-pl).min().round(2),(pm-pl).max().round(2))
dm=np.array([r['dur'][1] for r in rows]); dl=np.array([r['longmean'][1] for r in rows]); print('dur per-draw minus plug-in median',np.median(dm-dl).round(1),(dm-dl).min().round(1),(dm-dl).max().round(1))
a=np.array([r['amp'] for r in rows]); print('amp width median',np.median(a[:,2]-a[:,0]).round(2),'between SD',a[:,1].std(ddof=1).round(2))
print('relsd median',np.median([r['zsd'] for r in rows]).round(3),'range',min(r['zsd'] for r in rows).round(3),max(r['zsd'] for r in rows).round(3))
print('ess rate min',min(min(e['rate'] for e in r['ess']) for r in rows),'dur min',min(min(e['dur'] for e in r['ess']) for r in rows))
