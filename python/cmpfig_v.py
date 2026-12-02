import sys, numpy as np, pickle
from figstyle import *
sys.path.insert(0,'.'); from lib import FOI, TOI, FS
nj=np.round(TOI*FS).astype(int)+7; tf=nj/FS
cols={'full':'k','nolag':ORANGE,'nmf':SKY}; lab={'full':'Full (15 lags)','nolag':'No-lag Bayesian','nmf':'TF-NMF'}
fig,ax=plt.subplots(3,1,figsize=(7,5.6))
# (a) simulation, high SNR, seed 1
SV=pickle.load(open('sims_v.pkl','rb')); S=SV['B'][1]; env=S['truth']['env']; seg=(tf>=20)&(tf<=30)
ax[0].fill_between(tf[seg],0,(env[nj]**2/ (env[nj]**2).max())[seg],color=GREEN,alpha=.25,lw=0,label='True burst power')
for m in ['full','nmf']:
    L,Fr,T=S['fit'][m]; k=int(np.argmin(np.abs(FOI[Fr.argmax(0)]-20))); z=T[:,k]/np.percentile(T[:,k],99.9)
    ax[0].plot(tf[seg],z[seg],color=cols[m],lw=1,label=lab[m])
ax[0].set_title('(a) Simulated 20 Hz bursts with known envelopes'); ax[0].legend(ncol=3,loc='upper right'); ax[0].set_ylim(0,1.4); ax[0].set_ylabel('Normalized power'); ax[0].set_xlabel('Time (s)'); ax[0].set_xlim(20,30)
# (b) real data control 1
A=pickle.load(open('realcmp_v.pkl','rb')); t=np.arange(11700)/100+1
seg=(t>=40)&(t<=50)
for m in ['full','nolag','nmf']:
    z=A[m]['fac'][0]; ax[1].plot(t[seg],(z/np.percentile(z,99.9))[seg],color=cols[m],lw=1,label=lab[m])
ax[1].set_title('(b) Control 1, beta temporal factor'); ax[1].legend(ncol=3,loc='upper right'); ax[1].set_ylim(0,1.25); ax[1].set_xlabel('Time (s)'); ax[1].set_ylabel('Normalized activation'); ax[1].set_xlim(40,50)
# (c) lag factors: tone vs transient (sim) vs real
lags=np.arange(7,-8,-1)*1000/256
Sb=SV['B']
first=True; firstsplit=True
for s in sorted(Sb):
    L,Fr,T=Sb[s]['fit']['full']; pk=FOI[Fr.argmax(0)]; ks=[k for k in range(3) if abs(pk[k]-20)<=1]
    if len(ks)==1:
        k=ks[0]; ax[2].plot(lags,L[:,k]/L[:,k].mean(),color=GREEN,lw=1,label='Simulated bursts, 20 Hz component' if first else None); first=False
    else:
        for k in ks:
            ax[2].plot(lags,L[:,k]/L[:,k].mean(),'--',color=GREEN,lw=1.2,label=f'Data set {s}: 20 Hz split into two components' if firstsplit else None); firstsplit=False
from scipy.io import loadmat
m=loadmat('../results_tde15/control_01_tde15_results.mat'); Fr=m['freq_f'][:,:,0]; L=m['lag_f'][:,:,0]; k=int(np.argmax(FOI[Fr.argmax(0)]))
ax[2].plot(lags,L[:,k]/L[:,k].mean(),color='k',lw=2,label='Control 1 beta component')
ax[2].set_title('(c) Lag factors, normalized to their mean'); ax[2].set_xlabel('Lag (ms)'); ax[2].legend(ncol=2,loc='upper center'); ax[2].set_ylim(0.0,2.3); ax[2].set_ylabel('Weight / mean'); ax[2].set_xlim(lags.min(),lags.max())
for a in ax: a.spines[['top','right']].set_visible(False)
fig.tight_layout(h_pad=0.8); fig.savefig('../fig/baseline_comparison.png')
