import sys, numpy as np, pickle
import burst_detection_final as bd
A=pickle.load(open('realcmp_v.pkl','rb'))
# lag-averaging = averaging power over shifts of -27..+27 ms -> boxcar of 54.7 ms on the 100 Hz factor
def box(x,w_ms):
    # continuous boxcar width w_ms sampled at 10 ms: fractional-edge kernel
    h=w_ms/10/2; k=np.arange(-int(np.ceil(h)),int(np.ceil(h))+1).astype(float)
    wts=np.clip(h+0.5-np.abs(k),0,1); wts/=wts.sum(); return np.convolve(x,wts,'same')
def hf(x): d=np.diff(x); return (d**2).mean()/x.var()
print('roughness (mean sq. 1st diff / var): full %.4f  nolag %.4f'%(np.mean([hf(x) for x in A['full']['fac']]),np.mean([hf(x) for x in A['nolag']['fac']])))
for w in [0,30,54.7,80]:
    xs=[box(x,w) if w else x for x in A['nolag']['fac']]
    rc=[np.corrcoef(xs[i][10:-10],A['full']['fac'][i][10:-10])[0,1] for i in range(23)]
    ns=[]
    for x in xs:
        thr=A['full']['mult']*np.median(x); s,e=bd.epochs(x,thr); ns.append(len(s))
    print(f'no-lag smoothed {w:5.1f} ms: corr with full median {np.median(rc):.4f}; bursts at 4.1x median {np.mean(ns):.1f} (full 79.0)')
