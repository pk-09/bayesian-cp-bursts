import sys, glob, numpy as np, pickle
from multiprocessing import Pool
sys.path.insert(0,'.'); from lib import *; from lib import _mttkrp
import burst_detection_final as bd
from scipy.io import loadmat
files=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
def nncp_hals(Y,R=3,n_iter=300,n_init=3,seed=0):
    rng=np.random.default_rng(seed); best=None; YY=(Y**2).sum()
    for _ in range(n_init):
        F=[rng.random((d,R))+0.1 for d in Y.shape]
        for it in range(n_iter):
            for n in range(3):
                M=_mttkrp(Y,F,n); o=[F[m] for m in range(3) if m!=n]; G=(o[0].T@o[0])*(o[1].T@o[1])
                for r in range(R):
                    F[n][:,r]=np.maximum(1e-12,F[n][:,r]+(M[:,r]-F[n]@G[:,r])/G[r,r])
            # balance scale across modes
            nr=[np.linalg.norm(f,axis=0) for f in F]; g=np.prod(nr,axis=0)**(1/3)
            F=[f/nn*g for f,nn in zip(F,nr)]
        G=[f.T@f for f in F]; err=YY-2*(_mttkrp(Y,F,2)*F[2]).sum()+(G[0]*G[1]*G[2]).sum()
        if best is None or err<best[0]: best=(err,[f.copy() for f in F])
    return best[1]
def run(c):
    m=loadmat(files[c-1]); Y=mtmconvol_pow(m['embedded_data'])
    F=nncp_hals(Y,seed=c); print(c,flush=True); return c,F
if __name__=='__main__':
    with Pool(2) as p: out=dict(p.map(run,range(1,24),chunksize=1))
    pickle.dump(out,open('mlcp.pkl','wb'))
    foi=np.arange(5,41.); rc=[];nb=[];nm=[];db=[];dm=[];pk=0
    for c in range(1,24):
        m=loadmat(files[c-1])
        zb,pb=bd.select_beta(foi,[(m['freq_f'][:,:,r],m['time_f'][:,:,r]) for r in range(3)])
        zm,pm=bd.select_beta(foi,[(out[c][1],out[c][2])])
        rc.append(np.corrcoef(zb,zm)[0,1]); pk+=abs(pb.mean()-pm.mean())<0.5
        for z,nl,dl in [(zb,nb,db),(zm,nm,dm)]:
            x=z[:bd.N_ANALYSIS]; thr=4.1*np.median(x); s,e=bd.epochs(x,thr); nl.append(len(s)); dl.append(np.median(1e3*bd.vinding_durations(z,x,thr)))
    print(f'beta time factor corr Bayesian vs ML NNCP: median {np.median(rc):.4f}, min {np.min(rc):.4f}; same peak freq {pk}/23')
    print(f'bursts at 4.1x: Bayesian {np.mean(nb):.1f}, ML {np.mean(nm):.1f}, max |diff| {np.max(np.abs(np.array(nb)-np.array(nm)))}; median duration Bayesian {np.mean(db):.1f} ML {np.mean(dm):.1f} ms')
