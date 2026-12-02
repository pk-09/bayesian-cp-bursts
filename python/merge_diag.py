"""Assemble diag_parts_all/: the diagnostic chains of diag.py (diag_parts/) with the three chains that
rerun_invalid.py (stage diag) replaced under the valid-run rule (diag_parts_v/). Read by diag_an_v.py,
draws13v200.py and tau_lambda_check.py."""
import os, shutil, glob
os.makedirs('diag_parts_all', exist_ok=True)
for f in glob.glob('diag_parts/*.pkl'):
    shutil.copy(f, 'diag_parts_all/')
for f in glob.glob('diag_parts_v/*.pkl'):
    shutil.copy(f, 'diag_parts_all/')
print(len(glob.glob('diag_parts_all/*.pkl')), 'chains')
