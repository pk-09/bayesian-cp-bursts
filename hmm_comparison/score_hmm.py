"""Score the osl-dynamics TDE-HMM (best of 3 runs by free energy) on the benchmark and the real data.
alpha sample i <-> 100 Hz sample i+10 (TDE with 21 embeddings trims 10 samples at the start).
Bursts: contiguous visits of the burst state in the argmax state time course.
Burst state, rule: highest group-mean 13-30 Hz power in the state PSDs (osl-dynamics convention);
matched (simulations): state whose probability correlates best with the true burst power."""
import sys, os, json, pickle, numpy as np, pandas as pd
RES = os.path.abspath(sys.argv[1]); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'python')); sys.path.insert(0, os.getcwd())
exec(open('bench_an_v.py').read().split("variants = [")[0])
BENCH = R
OFF = 10

def run(group, r):
    d = f'{RES}/{group}/run{r}'
    return dict(alp=pickle.load(open(f'{d}/inf_params/alp.pkl', 'rb')), f=np.load(f'{d}/spectra/f.npy'),
                psd=np.load(f'{d}/spectra/psd.npy')[:, :, 0, :], files=json.load(open(f'{d}/files.json')),
                fe=json.load(open(f'{d}/summary.json'))['free_energy'])

def best(group):
    R = {r: run(group, r) for r in (1, 2, 3)}; b = min(R, key=lambda r: R[r]['fe']); return b, R

def bstate(R):
    m = R['psd'].mean(0); band = (R['f'] >= 13) & (R['f'] <= 30); return int(np.argmax(m[:, band].mean(1)))

def events(a, k, t0, t1):
    s = (a.argmax(1) == k).astype(int); d = np.diff(np.r_[0, s, 0])
    ev = np.c_[(np.where(d == 1)[0] + OFF) / 100.0, (np.where(d == -1)[0] + OFF) / 100.0]
    return ev[(ev[:, 0] >= t0) & (ev[:, 0] <= t1)]

out = []; summary = {}
for cond in conds:
    b, RR = best(cond); R = RR[b]; kr = bstate(R)
    summary[cond] = dict(best_run=b, fe=[RR[r]['fe'] for r in (1, 2, 3)], rule_state=kr)
    for sel in ('rule', 'matched'):
        agg = dict(nt=0, nd=0, tp=0, on=[], off=[], dur=[], split=0, merge=0); nsets = 0
        for i, nm in enumerate(R['files']):
            seed = int(nm.split('_')[-1].split('.')[0]); entry = BENCH[(cond, seed)]
            a = R['alp'][i]
            if sel == 'matched':
                tgrid = (np.arange(len(a)) + OFF) / 100.0
                tp = np.interp(tgrid, TF, entry['tp'])
                k = int(np.nanargmax([np.corrcoef(a[:, q], tp)[0, 1] if tp.std() > 0 else -1 for q in range(3)]))
            else:
                k = kr
            det = events(a, k, TF[0], TF[NA - 1]); r = score(det, entry['truth']); nsets += 1
            for key in ('nt', 'nd', 'tp', 'split', 'merge'): agg[key] += r[key]
            for key in ('on', 'off', 'dur'): agg[key] += list(r[key])
        P = agg['tp'] / agg['nd'] if agg['nd'] else np.nan; Rc = agg['tp'] / agg['nt'] if agg['nt'] else np.nan
        out.append(dict(cond=cond, sel=sel, precision=P, recall=Rc, f1=2 * P * Rc / (P + Rc) if agg['nt'] and agg['nd'] else np.nan,
                        false_per_min=(agg['nd'] - agg['tp']) / (nsets * MIN), onset_abs=1e3 * np.median(np.abs(agg['on'])) if agg['on'] else np.nan,
                        offset_abs=1e3 * np.median(np.abs(agg['off'])) if agg['off'] else np.nan, dur_err=1e3 * np.median(agg['dur']) if agg['dur'] else np.nan,
                        split=100 * agg['split'] / agg['nt'] if agg['nt'] else np.nan, merge=100 * agg['merge'] / agg['nd'] if agg['nd'] else np.nan,
                        n_true=agg['nt'], n_det=agg['nd']))
pd.set_option('display.width', 200)
print(pd.DataFrame(out).round(3).to_string())
print(json.dumps(summary, indent=0))
