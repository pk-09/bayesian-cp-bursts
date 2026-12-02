import sys, numpy as np
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
_,C,_=bd.load_tde15('../results_tde15'); NA=bd.N_ANALYSIS; G=1+bd.ALPHA_GRID
Z=[bd.select_beta(FOI,c)[0] for c in C]; CU=np.array([bd.corr_curve(z[:NA]) for z in Z])
rng=np.random.default_rng(0); B=[]
for _ in range(5000):
    i=rng.integers(0,23,23); B.append(G[np.nanargmax(np.nanmean(CU[i],0))])
B=np.array(B); print('bootstrap 95%% interval: %.1f - %.1f (median %.1f)'%(np.percentile(B,2.5),np.percentile(B,97.5),np.median(B)))
for m in (3.1,4.2):
    r=[];d=[]
    for z in Z:
        x=z[:NA]; thr=m*np.median(x); s,_=bd.epochs(x,thr); r.append(len(s)*60/(NA/100)); d.append(np.median(1e3*bd.vinding_durations(z,x,thr)))
    print(f'at {m}: rate {np.mean(r):.1f}/min, mean control median duration {np.mean(d):.1f} ms')
