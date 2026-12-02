"""Events per minute in the null conditions at the multiplier used for the real data (4.1 times the median),
on the valid chains only (Table A3, middle block)."""
import sys, numpy as np, pickle
sys.argv=['x']; exec(open('bench_an_v.py').read().split("GRID = ")[0])   # valid chains (bench_v.pkl)
for c in ['null_ap','null_nb','null_tr']:
    for m,s in [('full','rule'),('nolag','rule'),('nmf','rule')]:
        ok=[i for i in range(5) if VALID(R[(c,i)],m)]
        if not ok: print(c,m,'no valid chain in any of the 5 data sets'); continue
        n=[len(detect(series(R[(c,i)],m,s),4.1)) for i in ok]
        print(c,m,'at 4.1x median: %.1f events/min (%d data sets)'%(np.sum(n)/(len(ok)*MIN),len(ok)))
