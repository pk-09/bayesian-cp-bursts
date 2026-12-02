import sys, glob, numpy as np
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
from figstyle import *
from scipy.io import loadmat
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
F=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
_,C,R=bd.load_tde15('../results_tde15')
t=np.round(np.arange(1,120.0001,0.01),2)
def beta_idx(fr):
    pk=FOI[fr.argmax(0)]; return max([k for k in range(3) if 13<=pk[k]<=30],key=lambda q:pk[q]), pk
# ---- control 1 frequency factors, three runs
fig,axs=plt.subplots(1,3,figsize=(7,2.0),sharey=True)
for r,ax in enumerate(axs):
    fr=C[0][r][0]; b,pk=beta_idx(fr); col=comp_colors(pk,b)
    ax.axvspan(13,30,color='0.92',lw=0,zorder=0)
    for k in np.argsort(pk): ax.plot(FOI,fr[:,k]/fr[:,k].max(),color=col[k],lw=1.6 if k==b else 1.1,zorder=3 if k==b else 2)
    ax.set_title(f'Run {r+1}'); ax.set_xlabel('Frequency (Hz)'); ax.set_xlim(5,40); ax.set_ylim(0,1.05)
axs[0].set_ylabel('Normalized amplitude')
fig.legend([Line2D([],[],color=BETA,lw=1.6),Line2D([],[],color=BLUE,lw=1.1),Line2D([],[],color=GREEN,lw=1.1),Patch(color='0.92')],
           ['Selected beta component','Other component (lowest peak)','Other component (second peak)','Beta band (13–30 Hz)'],
           loc='lower center',ncol=4,bbox_to_anchor=(0.5,-0.12))
fig.tight_layout(); fig.savefig('../fig/control_01_tde_spectra.png'); plt.close(fig)
# ---- control 1 beta activation and threshold
z=bd.select_beta(FOI,C[0])[0]; xa=z[:bd.N_ANALYSIS]; ta=t[:bd.N_ANALYSIS]; thr=4.1*np.median(xa); s,e=bd.epochs(xa,thr)
fig,axs=plt.subplots(2,1,figsize=(7,3.6))
for ax,(a,b_),ttl in [(axs[0],(1,118),'(a) Full analysis window (1–118 s)'),(axs[1],(40,50),'(b) Detail, 40–50 s')]:
    m=(ta>=a)&(ta<=b_); ax.plot(ta[m],xa[m]/1e3,color='0.25',lw=0.4 if ax is axs[0] else 0.8)
    for i0,i1 in zip(s,e):
        if ta[i0]<=b_ and ta[i1-1]>=a: ax.plot(ta[i0:i1],xa[i0:i1]/1e3,color=BETA,lw=0.9 if ax is axs[0] else 1.6)
    ax.axhline(thr/1e3,color='k',ls='--',lw=0.8); ax.set_xlim(a,b_); ax.set_ylim(0,None); ax.set_title(ttl); ax.set_ylabel(r'$z$ ($\times 10^3$, a.u.)')
axs[1].set_xlabel('Time (s)')
axs[0].legend([Line2D([],[],color='0.25',lw=0.8),Line2D([],[],color=BETA,lw=1.6),Line2D([],[],color='k',ls='--',lw=0.8)],
              ['Beta activation $z$','Burst (supra-threshold segment)',f'Threshold: 4.1 × median = {thr/1e3:.2f} × 10³'],loc='upper left',ncol=3,bbox_to_anchor=(0,1.02))
axs[0].set_ylim(0,xa.max()/1e3*1.18)
fig.tight_layout(); fig.savefig('../fig/tf_thresh.png'); plt.close(fig)
# ---- control 1 waveforms
p=bd.sup_peaks(xa,thr); W=bd.snippets(R[0],p); print('snippets',len(W))
tt=(np.arange(W.shape[1])-bd.HALF_WIN)/256*1e3
fig,ax=plt.subplots(figsize=(3.4,2.4))
ax.plot(tt,W.T,color='0.75',lw=0.35); ax.plot(tt,W.mean(0),color='k',lw=1.6); ax.axvline(0,color='0.4',ls=':',lw=0.8)
ax.set_xlim(tt[0],tt[-1]); ax.set_xlabel('Time from alignment point (ms)'); ax.set_ylabel('Source amplitude (a.u.)')
ax.legend([Line2D([],[],color='0.75',lw=0.8),Line2D([],[],color='k',lw=1.6)],[f'Single bursts (n = {len(W)})','Mean'],loc='lower center',ncol=2,bbox_to_anchor=(0.5,1.0))
fig.tight_layout(); fig.savefig('../fig/control_01_tde_waveform.png'); plt.close(fig)
# ---- all controls grid
fig,axs=plt.subplots(5,5,figsize=(7,7.2),sharex=True,sharey=True)
for i,ax in enumerate(axs.flat):
    if i>=23: ax.axis('off'); continue
    keep=bd.consistent_runs(C[i]); sel=[]; ax.axvspan(13,30,color='0.92',lw=0)
    for r in range(3):
        fr=C[i][r][0]; b,pk=beta_idx(fr)
        if r in keep: sel.append(pk[b])
        for k in range(3):
            v=fr[:,k]/fr[:,k].max()
            if k==b: ax.plot(FOI,v,color=BETA,lw=1.3 if r in keep else 1.0,ls='-' if r in keep else '--',zorder=3)
            elif r==keep[0]: ax.plot(FOI,v,color='0.6',lw=0.7)
    ax.set_title(f'Control {i+1}: {np.mean(sel):.0f} Hz' if np.allclose(sel,np.round(np.mean(sel))) else f'Control {i+1}: {np.mean(sel):.1f} Hz',fontsize=7.5)
    ax.set_xlim(5,40); ax.set_ylim(0,1.05); ax.set_xticks([10,20,30,40])
for ax in axs[-1]: ax.set_xlabel('Frequency (Hz)')
for ax in axs[:,0]: ax.set_ylabel('Norm. amplitude')
for ax in axs[3,3:]: ax.xaxis.set_tick_params(labelbottom=True)
axs[4,3].legend([Line2D([],[],color=BETA,lw=1.3),Line2D([],[],color=BETA,lw=1.0,ls='--'),Line2D([],[],color='0.6',lw=0.7),Patch(color='0.92')],
    ['Selected beta component\n(each run used)','Runs of the non-selected\nsolution (controls 2, 14)','Other components\n(first run used)','Beta band (13–30 Hz)'],loc='center left',bbox_to_anchor=(-0.1,0.5),fontsize=7)
fig.tight_layout(h_pad=0.6,w_pad=0.4); fig.savefig('../fig/all_controls_spectra.png'); plt.close(fig)
