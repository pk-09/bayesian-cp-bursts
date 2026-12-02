import sys,os,numpy as np
sys.argv=['x','out/results']; src=open('score_hmm.py').read().split("out = []; summary")[0]; exec(src)
for cond in ('mixed','close','overlap'):
    b,RR=best(cond); R=RR[b]; k=bstate(R); on=[];off=[]; lag=[]
    for i,nm in enumerate(R['files']):
        e=BENCH[(cond,int(nm.split('_')[-1].split('.')[0]))]; a=R['alp'][i]
        tg=(np.arange(len(a))+OFF)/100.0; tp=np.interp(tg,TF,e['tp'])
        # cross-correlation lag between burst-state prob and true power
        x=(a[:,k]-a[:,k].mean()); y=tp-tp.mean()
        L=range(-30,31); c=[np.dot(x[30+l:len(x)-30+l],y[30:len(y)-30]) for l in L]; lag.append(list(L)[int(np.argmax(c))])
        r=score(events(a,k,TF[0],TF[NA-1]),e['truth']); on+=r['on']; off+=r['off']
    print(cond,'signed onset med %.0f ms, offset med %.0f ms; xcorr lag samples'%(1e3*np.median(on),1e3*np.median(off)),np.median(lag))
