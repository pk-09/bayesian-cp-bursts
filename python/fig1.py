import sys, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.io import loadmat
import burst_detection_final as bd
sys.path.insert(0,'.'); from lib import FOI
F=sorted(glob.glob('../results_tde15/control_*_tde15_results.mat'))
E=loadmat(F[0],variable_names=['embedded_data'])['embedded_data']; x=E[7]-E[7].mean()
P=bd.mtmconvol_pow(x[None,:]) if bd.mtmconvol_pow.__code__.co_argcount else None
P=np.asarray(P); print(P.shape)
np.save('fig1_P.npy',P)
