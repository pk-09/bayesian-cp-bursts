import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BLUE, GREEN, BETA, ORANGE, SKY = '#0072B2', '#009E73', '#D55E00', '#E69F00', '#56B4E9'
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False, 'axes.titlelocation': 'left',
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
def comp_colors(pk, beta):
    """beta component vermillion; the others blue (lower peak) and green (higher peak)."""
    import numpy as np
    others = [k for k in np.argsort(pk) if k != beta]
    return {beta: BETA, others[0]: BLUE, others[1]: GREEN}
