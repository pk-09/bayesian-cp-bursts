"""Apply the paper's run rule to every Python analysis: a Gibbs chain that does not detect
burn-in AND reach the FWSR stopping criterion within the iteration limit is rerun with a new
seed (seed + 100000*k, k = 1..10) until it does. Every attempt is logged to rerun_log.tsv.
Original outputs are left untouched; corrected outputs are written with suffix _v.

Usage: python3 rerun_invalid.py <stage>   stages: nolag_real bench sims surr sens relabel diag
"""
import sys, os, glob, pickle, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
from lib import *
from scipy.io import loadmat

FILES = sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
MAXK = 10
LOG = 'rerun_log.tsv'


def log(*a):
    with open(LOG, 'a') as f:
        f.write('\t'.join(map(str, a)) + '\n')


def until_valid(tag, fit, seed0, valid):
    """fit(seed) -> result with result['b'], result['e']; returns (result, attempts, seed, ok)."""
    for k in range(0, MAXK + 1):
        seed = seed0 + 100000 * k
        r = fit(seed); ok = valid(r)
        log(tag, k, seed, r['b'], r['e'], ok)
        print(tag, 'attempt', k, 'seed', seed, 'b', r['b'], 'e', r['e'], 'ok', ok, flush=True)
        if ok:
            return r, k, seed, True
    return r, MAXK, seed, False


valid500 = lambda r: r['e'] < 500


def bayes(Y, seed):
    F, b, e = bayes_cp(Y, seed=seed); return dict(F=F, b=b, e=e)


# ---------------------------------------------------------------- no-lag baseline on real data
def job_nolag(a):
    c, r = a
    Y = mtmconvol_pow(loadmat(FILES[c - 1])['embedded_data'][7:8])
    res, k, seed, ok = until_valid(f'nolag_real c{c} r{r}', lambda s: bayes(Y, s), 1000 * c + r, valid500)
    F = res['F']
    return (c, r), ((F[1], F[2], F[0], res['b'], res['e']), k, seed, ok)


def stage_nolag_real():
    N2 = pickle.load(open('real_nolag2.pkl', 'rb'))
    bad = [(c, i + 1) for c in N2 for i, run in enumerate(N2[c]) if run[4] >= 500]
    with Pool(2) as p:
        out = dict(p.map(job_nolag, bad, chunksize=1))
    new = {c: list(N2[c]) for c in N2}
    meta = {}
    for (c, r), (run, k, seed, ok) in out.items():
        new[c][r - 1] = run; meta[(c, r)] = dict(attempts=k + 1, seed=seed, ok=ok)
    pickle.dump(new, open('real_nolag2_v.pkl', 'wb')); pickle.dump(meta, open('real_nolag2_v_meta.pkl', 'wb'))


# ---------------------------------------------------------------- simulation benchmark
def job_bench(a):
    cond, seed, which = a
    import bench_gen as bg
    x, truth = bg.simulate(cond, seed)
    Y = mtmconvol_pow(tde_embed(x, 15))
    Yw = Y if which == 'full' else Y[7:8]
    res, k, s, ok = until_valid(f'bench {cond} {seed} {which}', lambda sd: bayes(Yw, sd), seed + 1, valid500)
    return (cond, seed, which), (res['F'], (res['b'], res['e']), k, s, ok)


def stage_bench():
    R = pickle.load(open('bench.pkl', 'rb'))
    jobs = [(c, s, m) for (c, s) in R for m in ('full', 'nolag') if R[(c, s)]['iters'][m][1] >= 500]
    with Pool(2) as p:
        out = dict(p.map(job_bench, jobs, chunksize=1))
    meta = {}
    for (c, s, m), (F, it, k, sd, ok) in out.items():
        R[(c, s)][m] = F; R[(c, s)]['iters'][m] = it; meta[(c, s, m)] = dict(attempts=k + 1, seed=sd, ok=ok)
    pickle.dump(R, open('bench_v.pkl', 'wb')); pickle.dump(meta, open('bench_v_meta.pkl', 'wb'))


# ---------------------------------------------------------------- illustrative simulations (Fig. 7)
def job_sim(a):
    which, s, m = a
    import sim
    x, truth = (sim.simA if which == 'A' else sim.simB)(s)
    Y = mtmconvol_pow(tde_embed(x, 15)); Yw = Y if m == 'full' else Y[7:8]
    res, k, sd, ok = until_valid(f'sim{which} {s} {m}', lambda q: bayes(Yw, q), 1, valid500)
    F = res['F']
    return (which, s, m), ((F[0], F[1], F[2]), (res['b'], res['e']), k, sd, ok)


def stage_sims():
    os.environ['AMP'] = '1.5'
    files = {'A': ['simA_1_2.pkl', 'simA_3.pkl'], 'B': ['simB_1_2_3_4_5.pkl', 'simB_6_7_8_9_10.pkl']}
    D = {w: {} for w in files}
    for w, fs in files.items():
        for f in fs: D[w].update(pickle.load(open(f, 'rb')))
    jobs = [(w, s, m) for w in D for s in sorted(D[w]) for m in ('full', 'nolag')]
    with Pool(2) as p:
        out = dict(p.map(job_sim, jobs, chunksize=1))
    meta = {}
    for (w, s, m), (F, it, k, sd, ok) in out.items():
        meta[(w, s, m)] = dict(iters=it, attempts=k + 1, seed=sd, ok=ok)
        if k > 0: D[w][s]['fit'][m] = F       # only replaced when the first (original) seed was invalid
    pickle.dump(D, open('sims_v.pkl', 'wb')); pickle.dump(meta, open('sims_v_meta.pkl', 'wb'))


# ---------------------------------------------------------------- surrogates
def job_surr(a):
    import surr
    c, k = a
    x = surr.source(loadmat(FILES[c - 1])['embedded_data'])
    rngseed = 5000 + c + (100 * k if k else 0)
    s = surr.surrogate(x, np.random.default_rng(rngseed))
    Y = mtmconvol_pow(tde_embed(s, 15))
    seed0 = 1000 * c + 7 + (10 * k if k else 0)
    res, n, sd, ok = until_valid(f'surr c{c} k{k}', lambda q: bayes(Y, q), seed0, valid500)
    F = res['F']
    return (c, k), (dict(lag=F[0], freq=F[1], time=F[2], it=(res['b'], res['e'])), n, sd, ok)


def stage_surr():
    S1 = pickle.load(open('surr.pkl', 'rb')); S5 = pickle.load(open('surr5.pkl', 'rb'))
    jobs = [(c, 0) for c in S1 if S1[c]['it'][1] >= 500] + [k for k in S5 if S5[k]['it'][1] >= 500]
    with Pool(2) as p:
        out = dict(p.map(job_surr, jobs, chunksize=1))
    meta = {}
    for (c, k), (d, n, sd, ok) in out.items():
        meta[(c, k)] = dict(attempts=n + 1, seed=sd, ok=ok)
        if k == 0: S1[c] = d
        else: S5[(c, k)] = d
    pickle.dump(S1, open('surr_v.pkl', 'wb')); pickle.dump(S5, open('surr5_v.pkl', 'wb'))
    pickle.dump(meta, open('surr_v_meta.pkl', 'wb'))


# ---------------------------------------------------------------- sensitivity
def job_sens(a):
    import sens
    c, v = a
    x = sens.source(loadmat(FILES[c - 1])['embedded_data'])
    if v == 'base': Y = mtmconvol_pow(tde_embed(x, 15))
    elif v == 'lag7': Y = mtmconvol_pow(tde_embed(x, 7))
    elif v == 'grid20': Y = mtmconvol_pow(tde_embed(x, 15), toi=sens.TOI20)
    else: Y = np.sqrt(mtmconvol_pow(tde_embed(x, 15)))

    def fit(seed):
        r = sens.post(Y, seed); r['b'], r['e'] = r['it']; return r
    res, n, sd, ok = until_valid(f'sens c{c} {v}', fit, 1000 * c + 1, valid500)
    return (c, v), (res, n, sd, ok)


def stage_sens():
    S = pickle.load(open('sens.pkl', 'rb'))
    jobs = [k for k in S if S[k]['it'][1] >= 500]
    with Pool(2) as p:
        out = dict(p.map(job_sens, jobs, chunksize=1))
    meta = {}
    for key, (res, n, sd, ok) in out.items():
        res.pop('b', None); res.pop('e', None); S[key] = res; meta[key] = dict(attempts=n + 1, seed=sd, ok=ok)
    pickle.dump(S, open('sens_v.pkl', 'wb')); pickle.dump(meta, open('sens_v_meta.pkl', 'wb'))


# ---------------------------------------------------------------- within-run relabeling check
PERMS = list(itertools.permutations(range(3)))


def job_relabel(c):
    Y = mtmconvol_pow(loadmat(FILES[c - 1])['embedded_data'])

    def fit(seed):
        hist, b, e = gibbs_nncp(Y, 3, 500, seed=seed); return dict(hist=hist, b=b, e=e)
    res, n, sd, ok = until_valid(f'relabel c{c}', fit, 1000 * c + 1, valid500)
    samp = res['hist'][res['b'] - 1:res['e']]
    V = np.array([np.concatenate(s, axis=0) for s in samp]); mu = V.mean(0); sg = V.std(0, ddof=1) + 1e-300
    nonid = 0
    for v in V:
        loss = [sum(np.log(sg[:, p[r]]).sum() + (((v[:, r] - mu[:, p[r]]) ** 2) / (2 * sg[:, p[r]] ** 2)).sum() for r in range(3)) for p in PERMS]
        nonid += PERMS[int(np.argmin(loss))] != (0, 1, 2)
    return c, dict(b=res['b'], e=res['e'], draws=len(V), nonid=nonid, attempts=n + 1, seed=sd, ok=ok)


def stage_relabel():
    with Pool(2) as p:
        out = dict(p.map(job_relabel, [14, 20], chunksize=1))
    pickle.dump(out, open('relabel_v.pkl', 'wb'))
    for c, d in out.items(): print('relabel', c, d, flush=True)


# ---------------------------------------------------------------- diagnostic chains (Table B1)
def job_diag(a):
    import diag
    c, r = a
    Y = mtmconvol_pow(loadmat(FILES[c - 1])['embedded_data'])

    def fit(seed):
        hist, b, e, fw, tau = diag.ns['gibbs_nncp'](Y, 3, 600, seed)
        return dict(hist=hist, b=b, e=e, fw=fw, tau=tau)
    valid = lambda q: q['b'] > 100 and q['fw'] is not None and q['e'] == q['b'] + diag.NPOST
    res, n, sd, ok = until_valid(f'diag c{c} r{r}', fit, 1000 * c + r, valid)
    hist, b, e, fw, tau = res['hist'], res['b'], res['e'], res['fw'], res['tau']
    out = [diag.funcs(hist[i], tau[i]) for i in range(b - 1, e)]
    zs = np.array([o['z'] for o in out if o is not None]); bs = np.array([o['b'] for o in out if o is not None])
    keep = {k: np.array([o[k] if o is not None else np.nan for o in out]) for k in ('tau', 'peak', 'centroid', 'rate', 'dur')}
    os.makedirs('diag_parts_v', exist_ok=True)
    pickle.dump(dict(b=b, e=e, fwsr=fw, scal=keep, zmean=zs.mean(0), bmean=bs.mean(0), zs=zs[:, ::50], bs=bs,
                     attempts=n + 1, seed=sd, ok=ok), open(f'diag_parts_v/{c}_{r}.pkl', 'wb'))
    return (c, r), dict(attempts=n + 1, seed=sd, ok=ok, b=b, e=e)


def stage_diag():
    bad = []
    for f in sorted(glob.glob('diag_parts/*.pkl')):
        d = pickle.load(open(f, 'rb'))
        if d['fwsr'] is None or d['b'] == 100:
            c, r = map(int, os.path.basename(f)[:-4].split('_')); bad.append((c, r))
    with Pool(2) as p:
        out = dict(p.map(job_diag, bad, chunksize=1))
    pickle.dump(out, open('diag_v_meta.pkl', 'wb'))


if __name__ == '__main__':
    {'nolag_real': stage_nolag_real, 'bench': stage_bench, 'sims': stage_sims, 'surr': stage_surr,
     'sens': stage_sens, 'relabel': stage_relabel, 'diag': stage_diag}[sys.argv[1]]()
    print('stage done', sys.argv[1], flush=True)
