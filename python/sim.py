"""Simulations. x(t) = pink noise (sd 1) + signal; 200 s at 256 Hz.
A  narrowband tone: 20 Hz sinusoid, amplitude 1.5, constant.
B  known transient envelope: 20 Hz bursts with Gaussian envelopes (FWHM 80-300 ms,
   peak amplitude 1.5, random phase, ~40/min, >=0.5 s apart) + 10 Hz alpha with slow
   amplitude modulation (0.7 +- 0.3) + pink noise.
Each run through: full method (15 lags, Bayesian NNCP), no-lag Bayesian NNCP, TF-NMF."""
import sys, os, numpy as np, pickle
AMP=float(os.environ.get('AMP','1.5'))
sys.path.insert(0,'.')
from lib import *
N=51200; t=np.arange(N)/FS
def pink(rng):
    w=np.fft.rfft(rng.standard_normal(N)); f=np.fft.rfftfreq(N,1/FS); f[0]=f[1]
    x=np.fft.irfft(w/np.sqrt(f),N); return x/x.std()
def simA(seed):
    rng=np.random.default_rng(seed)
    return pink(rng)+1.5*np.sin(2*np.pi*20*t+rng.uniform(0,2*np.pi)), None
def simB(seed):
    rng=np.random.default_rng(seed)
    env=np.zeros(N); bursts=[]; tt=0.5
    while True:
        tt+=0.5+rng.exponential(60/40-0.5)
        if tt>N/FS-0.5: break
        d=rng.uniform(0.08,0.30); s=d/2.3548
        env+=np.exp(-0.5*((t-tt)/s)**2); bursts.append((tt,d))
    env=np.minimum(env,1.0)*AMP
    beta=env*np.sin(2*np.pi*20*t+rng.uniform(0,2*np.pi))
    am=0.7+0.3*np.sin(2*np.pi*0.05*t+rng.uniform(0,6.3))
    alpha=am*np.sin(2*np.pi*10*t+rng.uniform(0,6.3))
    return pink(rng)+beta+alpha, dict(env=env,bursts=bursts)
def run(x):
    E=tde_embed(x,15); Y=mtmconvol_pow(E)
    Ff,_,_=bayes_cp(Y,seed=1)
    Fn,_,_=bayes_cp(Y[7:8],seed=1)
    W,H=nmf(Y[0+7],3,seed=1)
    return dict(full=(Ff[0],Ff[1],Ff[2]),nolag=(Fn[0],Fn[1],Fn[2]),nmf=(None,W,H))
if __name__=='__main__':
    which=sys.argv[1]; seeds=[int(s) for s in sys.argv[2].split(',')]
    res={}
    for s in seeds:
        x,truth=(simA if which=='A' else simB)(s)
        res[s]=dict(truth=truth,fit=run(x)); print(which,s,flush=True)
    tag='' if AMP==1.5 or which=='A' else f'lo'
    pickle.dump(res,open(f'sim{which}{tag}_{sys.argv[2].replace(",","_")}.pkl','wb'))
