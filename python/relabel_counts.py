import sys, glob, itertools, numpy as np, pickle
from multiprocessing import Pool
sys.path.insert(0,'.'); from lib import *
from scipy.io import loadmat
files=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
perms=list(itertools.permutations(range(3)))
def switching(c):
    Y=mtmconvol_pow(loadmat(files[c-1])['embedded_data'])
    hist,b,e=gibbs_nncp(Y,3,500,seed=1000*c+1); samp=hist[b-1:e]
    V=np.array([np.concatenate(s,axis=0) for s in samp]); mu=V.mean(0); sg=V.std(0,ddof=1)+1e-300
    nonid=0
    for v in V:
        loss=[sum(np.log(sg[:,p[r]]).sum()+(((v[:,r]-mu[:,p[r]])**2)/(2*sg[:,p[r]]**2)).sum() for r in range(3)) for p in perms]
        nonid+= perms[int(np.argmin(loss))]!=(0,1,2)
    return c,(nonid,len(V),b,e)
if __name__=='__main__':
    with Pool(2) as p: sw=dict(p.map(switching,range(1,24),chunksize=1))
    for c in sorted(sw): print(f'control {c}: burn-in {sw[c][2]}, stop {sw[c][3]}, retained draws {sw[c][1]}, non-identity {sw[c][0]}', flush=True)
    tot=sum(v[0] for v in sw.values()); n=sum(v[1] for v in sw.values())
    print(f'within-run label switching: {tot} of {n} retained draws needed a non-identity permutation; draws per run median {np.median([v[1] for v in sw.values()]):.0f}')
