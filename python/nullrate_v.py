import sys, numpy as np, pickle
sys.argv=['x']; exec(open('bench_an_v.py').read().split("GRID = ")[0])   # valid chains (bench_v.pkl); the no-lag model has no valid chain on the null data and is not reported
for c in ['null_ap','null_nb','null_tr']:
    for m,s in [('full','rule'),('nolag','rule'),('nmf','rule')]:
        n=[len(detect(series(R[(c,i)],m,s),4.1)) for i in range(5)]
        print(c,m,'at 4.1x median: %.1f events/min'%(np.sum(n)/(5*MIN)))
