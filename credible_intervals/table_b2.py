"""Rows of Table B2 (posterior medians and 95% credible intervals per control) and the chain statistics quoted in
Appendix B.4, from summary.pkl (analyse.py) and out/ (long_chains.py). Run from this folder after analyse.py."""
import pickle, numpy as np
rows = pickle.load(open('summary.pkl', 'rb'))
b = []; e = []; nd = []
for c in range(1, 24):
    for r in (1, 2, 3):
        d = pickle.load(open(f'out/c{c:02d}_r{r}.pkl', 'rb'))
        if len(d['attempts']) > 1: print('rerun: control', c, 'run', r, 'attempts (seed, burn-in, stop):', d['attempts'])
        b.append(d['burnin']); e.append(d['stop']); nd.append(int((d['metrics'][:, 4] == 0).sum()))
print(f'burn-in iteration: {min(b)}-{max(b)}, median {np.median(b):.0f}; stopping iteration: {min(e)}-{max(e)}; draws kept after the stopping point per chain: {sorted(set(nd))}')
print('draws per control:', sorted(set(sum(nd[3 * (r["c"] - 1) + i] for i in r['keep']) for r in rows)))
L = []
for r in rows:
    f, n = r['pf']; main = f[n.argmax()]; share = 100 * n.max() / n.sum()
    pf = f'{int(main)}' if share == 100 else f'{int(main)} ({share:.0f}\\%)' if round(share) < 100 else f'{int(main)} ({share:.1f}\\%)'
    L.append(f"{r['c']} & {r['rate'][1]:.1f} [{r['rate'][0]:.1f}, {r['rate'][2]:.1f}] & {r['dur'][1]:.1f} [{r['dur'][0]:.1f}, {r['dur'][2]:.1f}] & {pf} & {len(r['keep'])} \\\\")
open('tabB2_rows.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
