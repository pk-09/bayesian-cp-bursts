# posterior means from the first 13 post-burn-in draws vs all 200, per chain (controls without deviating chain, 11 and 14 excluded)
import pickle, numpy as np
dr=[];dd=[];rz=[];rb=[]
for c in range(1,24):
    if c in (11,14): continue
    for k in (1,2,3):
        d=pickle.load(open(f'diag_parts_all/{c}_{k}.pkl','rb')); S=d['scal']
        dr.append(abs(np.mean(S['rate'][:13])-np.mean(S['rate'][:200])))
        dd.append(abs(np.nanmean(S['dur'][:13])-np.nanmean(S['dur'][:200])))
        rz.append(np.corrcoef(d['zs'][:13].mean(0),d['zs'][:200].mean(0))[0,1])
        rb.append(np.corrcoef(d['bs'][:13].mean(0),d['bs'][:200].mean(0))[0,1])
f=lambda v:f"median {np.median(v):.4f} max {np.max(v):.4f} min {np.min(v):.4f}"
print('chains',len(dr)); print('|rate13-rate200| /min',f(dr)); print('|dur13-dur200| ms',f(dd)); print('corr activation',f(rz)); print('corr spectrum',f(rb))
