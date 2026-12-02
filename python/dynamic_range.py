"""Dynamic range of the selected beta activation of each control (maximum / median over the analysis window).
Quoted for control 19 in the paragraph on the all-beta alternative (few excursions above 5.9 times the median)."""
import numpy as np
import burst_detection_final as bd
foi, C, _ = bd.load_tde15(bd.RESULTS_DIR)
r = []
for runs in C:
    z, pk = bd.select_beta(foi, runs); x = z[:bd.N_ANALYSIS]; r.append(x.max() / np.median(x))
r = np.array(r); o = np.argsort(r)
print(' '.join(f'c{c + 1}:{v:.1f}' for c, v in enumerate(r)))
print(f'max/median of the beta activation: median over controls {np.median(r):.1f}; smallest: control {o[0] + 1} ({r[o[0]]:.1f}); '
      f'second smallest: control {o[1] + 1} ({r[o[1]]:.1f})')
