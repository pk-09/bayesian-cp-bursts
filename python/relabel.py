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
    return c,(nonid,len(V))
if __name__=='__main__':
    with Pool(2) as p: sw=dict(p.map(switching,range(1,24),chunksize=1))
    tot=sum(v[0] for v in sw.values()); n=sum(v[1] for v in sw.values())
    print(f'within-run label switching: {tot} of {n} retained draws needed a non-identity permutation; draws per run median {np.median([v[1] for v in sw.values()]):.0f}')
    # across runs: structural agreement (Tucker congruence of unit-normalised factors, product over modes)
    foi=np.arange(5,41.)
    for c in range(1,24):
        m=loadmat(files[c-1]); runs=[[m['lag_f'][:,:,r],m['freq_f'][:,:,r],m['time_f'][:,:,r]] for r in range(3)]
        def cong(A,B):
            best=None
            for p in perms:
                cc=[np.prod([ (A[n][:,k]@B[n][:,p[k]])/np.linalg.norm(A[n][:,k])/np.linalg.norm(B[n][:,p[k]]) for n in range(3)]) for k in range(3)]
                if best is None or min(cc)>min(best[1]): best=(p,cc)
            return best
        out=[]; 
        for i,j in [(0,1),(0,2),(1,2)]:
            p,cc=cong(runs[i],runs[j]); out.append(min(cc))
        pk=[sorted(foi[runs[r][1].argmax(0)].astype(int).tolist()) for r in range(3)]
        sel=[]
        for r in range(3):
            q=foi[runs[r][1].argmax(0)]; cand=[k for k in range(3) if 13<=q[k]<=30]; sel.append(int(max(q[k] for k in cand)))
        flag='' if min(out)>0.99 else '  <-- structurally different runs'
        if min(out)<=0.99 or c in (2,14): print(f'control {c}: min congruence across run pairs {min(out):.3f}; component peaks per run {pk}; selected {sel}{flag}')
    allc=[]
