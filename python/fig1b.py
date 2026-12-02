import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
P=np.load('fig1_P.npy')[0]; t=np.round(np.arange(1,120.0001,0.01),2); f=np.arange(5,41)
_, CTRL, _ = bd.load_tde15('../results_tde15')
z=bd.select_beta(FOI, CTRL[0])[0]; xa=z[:bd.N_ANALYSIS]; thr=4.1*np.median(xa); s,e=bd.epochs(xa,thr)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(7.2,5.4)); gs=fig.add_gridspec(2,3,height_ratios=[1,1],hspace=0.62,wspace=0.55)
vmax=np.percentile(P,99.5)
ax=fig.add_subplot(gs[0,:]); im=ax.pcolormesh(t,f,P,shading='auto',cmap='cividis',vmin=0,vmax=vmax,rasterized=True)
for y in (13,30): ax.axhline(y,color='w',ls='--',lw=0.8)
ax.set_xlabel('Time (s)'); ax.set_ylabel('Frequency (Hz)'); ax.set_title('(a) Multitaper power, 1–120 s',loc='left')
cb=fig.colorbar(im,ax=ax,pad=0.01,fraction=0.03); cb.set_label('Power (a.u.)')
ax=fig.add_subplot(gs[1,0]); ax.plot(f,P.mean(1),color='k',lw=1.2); ax.axvspan(13,30,color='0.88',zorder=0)
ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('Mean power (a.u.)'); ax.set_title('(b) Mean spectrum',loc='left'); ax.set_xlim(5,40); ax.set_ylim(bottom=0)
ax=fig.add_subplot(gs[1,1:]); m=(t>=40)&(t<=50)
ax.pcolormesh(t[m],f,P[:,m],shading='auto',cmap='cividis',vmin=0,vmax=vmax,rasterized=True)
for y in (13,30): ax.axhline(y,color='w',ls='--',lw=0.8)
tz=t[:len(xa)]
for a,b in zip(s,e):
    if tz[b]>=40 and tz[a]<=50: ax.plot([max(tz[a],40),min(tz[b],50)],[1.04,1.04],color='#E8112D',lw=10,solid_capstyle='butt',clip_on=False,transform=ax.get_xaxis_transform())
ax.set_xlim(40,50); ax.set_ylim(5,40); ax.set_xlabel('Time (s)'); ax.set_ylabel('Frequency (Hz)'); ax.set_title('(c) 40–50 s; red: detected bursts',loc='left',pad=22)
fig.savefig('../fig/control_01_spectrogram.png',dpi=300,bbox_inches='tight'); fig.savefig('fig1_check.png',dpi=90,bbox_inches='tight')
print(len(s))
