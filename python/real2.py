import sys, numpy as np, pickle, glob
from multiprocessing import Pool
sys.path.insert(0,'.'); from lib import *
from scipy.io import loadmat
files=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
def run(c):
    Y=mtmconvol_pow(loadmat(files[c-1])['embedded_data'][7:8])
    runs=[]
    for r in range(1,4):
        F,b,e=bayes_cp(Y,seed=1000*c+r); runs.append((F[1],F[2],F[0],b,e))
    return c,runs
if __name__=='__main__':
    with Pool(2) as p: out=dict(p.map(run,range(1,24),chunksize=1))
    pickle.dump(out,open('real_nolag2.pkl','wb')); print('done')
