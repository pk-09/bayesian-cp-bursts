import sys, numpy as np
from scipy.optimize import linear_sum_assignment
sys.argv=['x']; exec(open('bench_an_v.py').read().split("GRID = ")[0])
for m,s,g,conds in [('full','oracle',5.7,['mixed','close','overlap']),('nolag','oracle',6.5,['mixed','close','overlap']),('nolag','oracle',6.5,['mixed']),('full','oracle',5.7,['mixed']),('nmf','oracle',6.0,['mixed','close','overlap']),('bp','-',2.6,['mixed','close','overlap'])]:
    td=[];dd=[];n=0
    for c in conds:
        for i in range(10):
            d=R[(c,i)]
            if not VALID(d,m): continue
            n+=1; det=detect(series(d,m,s),g); r=score(det,d['truth']); T=r['tr']
            if not len(det): continue
            Ti=np.c_[T[:,0]-T[:,1]/2,T[:,0]+T[:,1]/2]
            O=np.maximum(0,np.minimum(Ti[:,None,1],det[None,:,1])-np.maximum(Ti[:,None,0],det[None,:,0]))
            ri,ci=linear_sum_assignment(-O)
            for a,b in zip(ri,ci):
                if O[a,b]>0: td.append(T[a,1]); dd.append(det[b,1]-det[b,0])
    print(m,conds,'sets',n,'r=%.2f'%np.corrcoef(td,dd)[0,1])
