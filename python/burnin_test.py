import sys, glob, numpy as np, pickle
from multiprocessing import Pool
sys.path.insert(0,'.'); from lib import *
from lib import _geweke
from scipy.io import loadmat
files=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
src=open('lib.py').read().replace("    return hist, burnin, final\n","    return hist, burnin, final, np.array(lam_h), np.array(tau_h)\n",1)
ns={}; exec(compile(src,'lb','exec'),ns)
def run(a):
    c,seed=a
    Y=mtmconvol_pow(loadmat(files[c-1])['embedded_data'])
    h,b,e,L,T=ns['gibbs_nncp'](Y,3,500,seed); del h
    return a,(b,e,L,T)
if __name__=='__main__':
    jobs=[(c,s) for c in (13,14,17) for s in [77001,77002,77003,77004,77005]]+[(14,14001),(17,17003)]
    with Pool(2) as p: out=dict(p.map(run,jobs,chunksize=1))
    pickle.dump(out,open('burnin_test.pkl','wb'))
    for c in (13,14,17):
        r=[out[(c,s)][:2] for s in [77001,77002,77003,77004,77005]]
        print('control',c,'new seeds: (burn-in, stop) =',r)
    for key in [(14,14001),(17,17003)]:
        b,e,L,T=out[key]; print('python seed',key,'burn-in',b,'stop',e)
        if e>=500:
            for it in (150,250,350,500):
                Lc=L[100:it]; Tc=T[100:it]
                z=[_geweke(Lc[:,r]) for r in range(3)]+[_geweke(Tc)]
                print('   at iteration',it,'Geweke z (lambda1-3, tau):',np.round(z,1))
            print('   tau: mean of iterations 101-150 %.6g, 451-500 %.6g; lambda drift', np.round(L[100:150].mean(0)-L[450:500].mean(0),4))
