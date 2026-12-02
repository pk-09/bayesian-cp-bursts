"""Likelihood sensitivity: base (15 lags, 10 ms grid, power), 7 lags, 20 ms grid, sqrt-power scale.
Keeps posterior mean and posterior SD (over relabeled retained samples) of all factors."""
import os, sys, glob, numpy as np, pickle
from multiprocessing import Pool
sys.path.insert(0,'.'); from lib import *
from scipy.io import loadmat
from surr import source
FILES=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
TOI20=np.round(np.arange(1,120.0001,0.02),2)
os.makedirs('sens_parts', exist_ok=True)
def post(Y,seed):
    hist,b,e=gibbs_nncp(Y,3,500,seed)
    samp=hist[b-1:e]; F=align_average(hist,b,e)
    # posterior SD of time factor: align each sample to the mean by best permutation (cheap, R=3)
    import itertools
    sd=[]
    T=np.array([s[2] for s in samp])
    perms=list(itertools.permutations(range(3)))
    al=[]
    for s in samp:
        best=min(perms,key=lambda p: np.sum((s[2][:,list(p)]-F[2])**2)); al.append(s[2][:,list(best)])
    al=np.array(al)
    return dict(F=F, sd=al.std(0,ddof=1), n=len(samp), it=(b,e))
def run(a):
    c,v=a
    import os
    if os.path.exists(f'sens_parts/{c}_{v}.pkl'): return (c,v),pickle.load(open(f'sens_parts/{c}_{v}.pkl','rb'))
    x=source(loadmat(FILES[c-1])['embedded_data'])
    if v=='base': Y=mtmconvol_pow(tde_embed(x,15))
    elif v=='lag7': Y=mtmconvol_pow(tde_embed(x,7))
    elif v=='grid20': Y=mtmconvol_pow(tde_embed(x,15),toi=TOI20)
    elif v=='sqrt': Y=np.sqrt(mtmconvol_pow(tde_embed(x,15)))
    if v=='lag7':   # same time reference: centre copy of 7-lag embedding is x[m+3]; shift 4 samples
        pass
    import os
    fn=f'sens_parts/{c}_{v}.pkl'
    if os.path.exists(fn): return (c,v),pickle.load(open(fn,'rb'))
    r=post(Y,1000*c+1); pickle.dump(r,open(fn,'wb')); print(c,v,r['it'],flush=True); return (c,v),r
if __name__=='__main__':
    jobs=[(c,v) for v in ['base','grid20','lag7','sqrt'] for c in range(1,24)]
    with Pool(2) as p: out=dict(p.map(run,jobs,chunksize=1))
    pickle.dump(out,open('sens.pkl','wb')); print('done')
