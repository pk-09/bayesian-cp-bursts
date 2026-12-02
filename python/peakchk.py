import sys, numpy as np
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
_, CTRL, _ = bd.load_tde15('../results_tde15')
for c in range(23):
    runs=CTRL[c]; keep=bd.consistent_runs(runs)
    fr=[]
    for i in keep:
        F=runs[i][0]; pk=FOI[F.argmax(0)]; cand=[k for k in range(F.shape[1]) if 13<=pk[k]<=30]; k=max(cand,key=lambda q:pk[q])
        fr.append(F[:,k]/F[:,k].max())
    b=np.mean(fr,0); p=b.argmax(); f=FOI
    above=f[b>=0.5]; lo=f[:p][b[:p]<0.5]; hi=f[p:][b[p:]<0.5]
    lo_e= lo.max() if len(lo) else None; hi_e= hi.min() if len(hi) else None
    print(f"c{c+1:02d} peak {f[p]:.0f} Hz  FWHM {(hi_e-lo_e) if lo_e is not None and hi_e is not None else 'open'}  lower half-max {lo_e}  upper {hi_e}  value@5Hz {b[0]:.2f} @40Hz {b[-1]:.2f}")
