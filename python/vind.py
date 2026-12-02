import sys, glob, numpy as np
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import TOI, FS; from surr import source
from scipy.io import loadmat; from scipy.signal import firwin, filtfilt, hilbert
RD='../results_tde15'; NA=bd.N_ANALYSIS
B=firwin(257,[13,30],pass_zero=False,fs=FS); NJ=np.round(TOI*FS).astype(int)+7
files=sorted(glob.glob(RD+'/control_*_tde15_results.mat'))
rates=[];meds=[];pooled=[]
for f in files:
    e=np.abs(hilbert(filtfilt(B,[1.0],source(loadmat(f)['embedded_data']))))[NJ]
    x=e[:NA]; thr=2.0*np.median(x); s,_=bd.epochs(x,thr); d=1e3*bd.vinding_durations(e,x,thr)
    rates.append(len(s)*60/(NA/100)); meds.append(np.median(d)); pooled+=list(d)
rates=np.array(rates); meds=np.array(meds); pooled=np.array(pooled)
print(f'rate {rates.mean():.1f} +- {rates.std(ddof=1):.1f} /min; control-median dur mean {meds.mean():.1f}; pooled median {np.median(pooled):.1f} ms, 95% {np.percentile(pooled,2.5):.1f}-{np.percentile(pooled,97.5):.1f}')
