import json, pickle, numpy as np
from figstyle import *
T=json.load(open('thresh.json'))
fig,ax=plt.subplots(1,3,figsize=(7,2.2))
m=np.array(T['curve']['mult']); r=np.array(T['curve']['mean_r']); sd=np.array(T['curve']['sd']); re=np.array(T['env']['env_curve'])
for a in ax: a.axvspan(3.1,4.2,color='#e6e6e6',lw=0,zorder=0); a.axvline(4.1,color=BETA,lw=1.0,ls='--',zorder=1)
ax[0].plot(m,r,color='k',lw=1.4,label='Beta activation (this paper)'); ax[0].fill_between(m,r-sd,r+sd,color='k',alpha=.12,lw=0)
ax[0].plot(m,re,color=BLUE,lw=1.2,ls='-.',label='13–30 Hz Hilbert envelope')
ax[0].set_xlabel('Threshold (× median)'); ax[0].set_ylabel('Mean correlation'); ax[0].set_title('(a) Calibration objective')
ax[0].legend(loc='upper right'); ax[0].set_ylim(0,1.3); ax[0].set_yticks([0,0.2,0.4,0.6,0.8,1.0])
s=T['sweep']; g=np.array(s['mult'])
for a,key,lab,ttl in [(ax[1],'rate','Burst rate (per min)','(b) Burst rate'),(ax[2],'dur','Median duration (ms)','(c) Median duration')]:
    mu=np.array(s[key]); e=np.array(s[key+'_sd']); a.plot(g,mu,color='k',lw=1.4); a.fill_between(g,mu-e,mu+e,color='k',alpha=.12,lw=0)
    a.set_xlabel('Threshold (× median)'); a.set_ylabel(lab); a.set_title(ttl)
for a in ax: a.set_xlim(1 if a is ax[0] else 2,6); a.spines[['top','right']].set_visible(False)
ax[2].set_ylim(0,ax[2].get_ylim()[1])
fig.tight_layout(w_pad=1.0); fig.savefig('../fig/threshold_calibration.png')
# run agreement
d=pickle.load(open('agree.pkl','rb'))
fig,ax=plt.subplots(2,1,figsize=(7,3.3),sharex=True)
for a,key,lab in [(ax[0],'temp','Temporal correlation\nbetween runs'),(ax[1],'f1','Event agreement\nbetween runs (F1)')]:
    k=d[d.kept]; x=d[~d.kept]
    a.scatter(k.c+np.tile([-0.15,0,0.15],100)[:len(k)],k[key],s=9,color='k',label='Averaged runs',zorder=3)
    a.scatter(x.c,x[key],s=22,marker='x',color=BETA,linewidths=1.0,label='Pair involving the non-selected solution',zorder=3)
    a.set_ylabel(lab); a.set_ylim(0.2,1.03)
ax[0].legend(loc='lower left'); ax[1].set_xlabel('Control'); ax[1].set_xticks(range(1,24))
fig.tight_layout(h_pad=0.6); fig.savefig('../fig/run_agreement.png')
