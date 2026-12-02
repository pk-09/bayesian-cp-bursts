import sys, numpy as np, pickle, glob
sys.path.insert(0,'.')
from lib import *
from scipy.io import loadmat
part=int(sys.argv[1])
files=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
out={}
for c,p in enumerate(files,1):
    if c%2!=part: continue
    E=loadmat(p)['embedded_data']
    Y=mtmconvol_pow(E[7:8])           # x(t): the un-delayed copy -> 1 x 36 x T
    runs=[]
    for r in range(1,4):
        F,b,e=bayes_cp(Y,seed=1000*c+r)
        runs.append((F[1],F[2],b,e))
    W,H=nmf(Y[0],3,seed=c)
    out[c]=dict(nolag=runs,nmf=(W,H))
    print(c,[(x[2],x[3]) for x in runs],flush=True)
pickle.dump(out,open(f'real_{part}.pkl','wb'))
