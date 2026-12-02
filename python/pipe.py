import sys, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from scipy.io import loadmat
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
plt.rcParams.update({'font.size':7.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.6})
F=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
E=loadmat(F[0],variable_names=['embedded_data'])['embedded_data']; fs=256
P=np.load('fig1_P.npy')[0]; t=np.round(np.arange(1,120.0001,0.01),2)
_,C,_=bd.load_tde15('../results_tde15'); fr,tm,lg,_=C[0][0]
pk=FOI[fr.argmax(0)]; order=np.argsort(pk); beta=max([k for k in range(3) if 13<=pk[k]<=30],key=lambda q:pk[q])
z=bd.select_beta(FOI,C[0])[0]; xa=z[:bd.N_ANALYSIS]; thr=4.1*np.median(xa); s,e=bd.epochs(xa,thr)
from figstyle import comp_colors
COL=comp_colors(pk,beta)
fig=plt.figure(figsize=(7.2,2.9))
W=0.15; X=[0.02,0.225,0.435,0.64,0.85]; top=0.80; bot=0.16
def title(i,txt): fig.text(X[i],0.95,txt,fontsize=8,fontweight='bold',va='top')
# 1 source signal
title(0,'1  Source signal')
ax=fig.add_axes([X[0],0.45,W,0.38]); a0=int(45*fs); seg=E[7,a0:a0+2*fs]; ax.plot(np.arange(len(seg))/fs,seg,color='k',lw=0.5)
ax.set_yticks([]); ax.set_xlabel('Time (s)',labelpad=1); ax.set_xlim(0,2); ax.spines['left'].set_visible(False)
fig.text(X[0],0.27,'Right-hand parcel\n(Schaefer 14), 256 Hz,\neyes-open rest',fontsize=7,va='top')
# 2 delay embedding
title(1,'2  Delay embedding')
ax=fig.add_axes([X[1],0.30,W,0.53]); n=int(0.25*fs); b0=a0+int(0.6*fs)
for l in range(15):
    y=E[l,b0:b0+n]; y=(y-y.mean())/ (E[7,b0:b0+n].std()*4); ax.plot(np.arange(n)/fs*1e3,y-l*0.55,color=plt.cm.cividis(l/16),lw=0.6)
ax.set_yticks([0,-7*0.55,-14*0.55]); ax.set_yticklabels(['+7','0','−7']); ax.set_xlabel('Time (ms)',labelpad=1)
fig.text(X[1],0.13,'15 lagged copies\n(lags −7…+7 samples,\n54.7 ms window)',fontsize=7,va='top')
# 3 tensor
title(2,'3  Power tensor')
m=(t>=44)&(t<=48)
for d,a in [(2,0.35),(1,0.6),(0,1.0)]:
    ax=fig.add_axes([X[2]+0.012+0.012*d,0.36+0.035*d,W-0.035,0.40]); ax.pcolormesh(t[m],FOI,P[:,m],cmap='cividis',shading='auto',vmin=0,vmax=np.percentile(P,99.5),alpha=a,rasterized=True)
    ax.set_xticks([]); ax.set_yticks([]) if d else None
    if d==0: ax.set_yticks([10,20,30,40]); ax.tick_params(labelsize=6,pad=1); ax.set_xlabel('time',labelpad=1); ax.set_ylabel('Hz',labelpad=0)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.5)
fig.text(X[2]+W+0.012,0.70,'lag',fontsize=7,style='italic',ha='left')
fig.text(X[2],0.27,'multitaper power of\neach copy: 15 lags ×\n36 freq. × 11901 times',fontsize=7,va='top')
# 4 Bayesian NNCP
title(3,'4  Bayesian CP, R = 3')
h=0.15; gap=0.035
for row,k in enumerate(order[::-1]):
    yb=0.70-row*(h+gap)
    a1=fig.add_axes([X[3],yb,0.03,h]); a1.plot(range(-7,8),lg[:,k]/lg[:,k].mean(),color=COL[k],lw=1); a1.set_ylim(0.5,1.5); a1.set_xticks([]); a1.set_yticks([])
    a2=fig.add_axes([X[3]+0.038,yb,0.045,h]); a2.plot(FOI,fr[:,k],color=COL[k],lw=1); a2.set_xticks([]); a2.set_yticks([])
    a3=fig.add_axes([X[3]+0.091,yb,0.07,h]); a3.plot(t[m],tm[m,k],color=COL[k],lw=0.5); a3.set_xticks([]); a3.set_yticks([])
    if row==2:
        a1.set_xlabel('lag',labelpad=1); a2.set_xlabel('freq.',labelpad=1); a3.set_xlabel('time',labelpad=1)
    if k==beta: fig.text(X[3]-0.014,yb+h/2,'β',fontsize=9,color=COL[k],va='center',fontweight='bold')
fig.text(X[3],0.13,'Gibbs sampling, 3 runs;\nrelabeling, diagnostics,\nrun comparison',fontsize=7,va='top')
# 5 bursts
title(4,'5  Bursts')
ax=fig.add_axes([X[4],0.45,0.14,0.38]); mm=slice(int((44-1)*100),int((48-1)*100))
tt=t[:len(xa)][mm]; ax.plot(tt,xa[mm]/np.median(xa),color=COL[beta],lw=0.6); ax.axhline(4.1,color='k',ls='--',lw=0.7)
for a,b in zip(s,e):
    if 44<=t[a]<=48: ax.axvspan(t[a],t[b],color='0.75',lw=0,zorder=0)
ax.set_yticks([]); ax.text(tt[-1],4.3,'4.1 × median',fontsize=6.5,ha='right',va='bottom'); ax.set_xticks([]); ax.set_xlabel('Time',labelpad=1)
fig.text(X[4],0.27,'beta activation z,\ngroup threshold;\nrate, duration,\nwaveform',fontsize=7,va='top')
for i in range(4):
    fig.add_artist(FancyArrowPatch((X[i]+W+0.004,0.62),(X[i+1]-0.012,0.62),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=9,lw=0.8,color='0.3'))
fig.savefig('../fig/pipeline_overview.png',dpi=300,bbox_inches='tight'); fig.savefig('pipe_check.png',dpi=110,bbox_inches='tight')
