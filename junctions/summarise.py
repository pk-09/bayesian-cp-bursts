"""Pooled summary of junctions.py (junctions_results.pkl): number of junctions, size of the signal jump at
junctions, and bursts at junctions against a null of uniformly placed junctions (2000 placements per control,
pooled over controls). Run from this folder after junctions.py."""
import pickle, numpy as np
R = pickle.load(open('junctions_results.pkl', 'rb'))
rf = np.array([r['r_full'] for r in R])
print(f'identity: all r_full = 1: {bool(np.all(rf > 0.999999))} min r {rf.min()}')
nj = np.array([r['n_junctions_first100'] for r in R]); nw = np.array([r['n_junctions_in_window'] for r in R])
print(f"junctions in first 100 epochs: total {nj.sum()} (block {sum(r['n_block'] for r in R)}, rejected {sum(r['n_rejected'] for r in R)}); "
      f"per control median {np.median(nj):.0f}, range {nj.min()}-{nj.max()}; within the 117 s burst window: total {nw.sum()}, median {np.median(nw):.0f}, range {nw.min()}-{nw.max()}")
jr = np.array([r['jump_ratio_median'] for r in R if r['jump_ratio_median'] is not None])
cr = np.array([r['contiguous_ratio_median'] for r in R if r['contiguous_ratio_median'] is not None])
pc = np.concatenate([np.ravel(r['jump_percentiles']) for r in R if r['jump_percentiles'] is not None and len(np.ravel(r['jump_percentiles']))])
print(f'jump at junction / median neighbour difference: median over controls {np.median(jr):.2f} (range {jr.min():.2f}-{jr.max():.2f}); at contiguous boundaries {np.median(cr):.2f}; '
      f'junction jumps percentile within control: median {np.median(pc):.0f}, {100 * np.mean(pc > 95):.0f}% above 95th, {100 * np.mean(pc > 99):.0f}% above 99th')
nb = sum(r['n_bursts'] for r in R)
so = sum(r['straddle_obs'] for r in R); sn = np.sum([r['null_s'] for r in R], axis=0)
no = sum(r['near_obs'] for r in R); nn = np.sum([r['null_n'] for r in R], axis=0)
print(f'bursts {nb}; straddling a junction: observed {so} ({100 * so / nb:.1f}%), null mean {sn.mean():.1f}, p(null>=obs)={np.mean(sn >= so):.3f}')
print(f'peak within 0.25 s of a junction: observed {no} ({100 * no / nb:.1f}%), null mean {nn.mean():.1f}, p={np.mean(nn >= no):.3f}')
print(f"controls with straddling bursts: {sum(r['straddle_obs'] > 0 for r in R)}")
