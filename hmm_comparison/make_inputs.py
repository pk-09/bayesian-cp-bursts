"""Inputs for the osl-dynamics TDE-HMM comparison: 1-45 Hz zero-phase filter, 256 -> 100 Hz.
Real: the same 200 s segment (first 100 epochs) as the tensor, reconstructed from the embedded copies.
Sim: the 45 benchmark data sets, regenerated from their seeds (truth checked against bench_v.pkl).
Writes <out>/real/control_XX.npy and <out>/sim/<condition>/<condition>_<seed>.npy, the layout read by run_hmm.py.
Usage (from the python/ folder, after bench_gen.py and rerun_invalid.py bench):
    python ../hmm_comparison/make_inputs.py ../hmm_comparison/data"""
import os, sys, glob, pickle, numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.io import loadmat
sys.path.insert(0,'.')
import bench_gen as bg
OUT=sys.argv[1]
sos=butter(5,[1,45],btype='band',fs=256,output='sos')
prep=lambda x:(resample_poly(sosfiltfilt(sos,x),25,64)).astype(np.float32)[:,None]
B=pickle.load(open('bench_v.pkl','rb'))
os.makedirs(f'{OUT}/real',exist_ok=True)
FILES=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
assert FILES, 'no results in ../results_tde15 (run this script from the python/ folder)'
for f in FILES:
    c=int(f.split('control_')[1][:2]); E=loadmat(f)['embedded_data']
    x=np.concatenate([E[14],E[0][-14:]]); assert np.allclose(E[7],x[7:len(x)-7])
    np.save(f'{OUT}/real/control_{c:02d}.npy',prep(x))
for cond in ('mixed','close','overlap','null_ap','null_nb','null_tr'):
    os.makedirs(f'{OUT}/sim/{cond}',exist_ok=True)
    for s in range(10 if cond in ('mixed','close','overlap') else 5):
        x,tr=bg.simulate(cond,s); assert np.allclose(tr,B[(cond,s)]['truth'])
        np.save(f'{OUT}/sim/{cond}/{cond}_{s}.npy',prep(x))
print('ok', len(x), prep(x).shape)
