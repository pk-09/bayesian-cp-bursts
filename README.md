# Bayesian CP tensor decomposition for resting-state M/EEG burst analysis

Code for the paper

> P. Kishore, G. Nascimento Costa, M. Metzger, M. Muthuraman, B. Nasseroleslami and K. M. Soodhalter,
> "Bayesian CP Tensor Decomposition Framework for Resting-State M/EEG Burst Analysis" (submitted).

The method builds a lag × frequency × time power tensor from a time-delay-embedded source signal,
decomposes it with a Bayesian nonnegative CP model sampled by Gibbs sampling, selects the beta
component, and detects bursts in its scale-invariant activation with a group-calibrated threshold.

## Repository layout

| Folder | Contents |
|---|---|
| `matlab/` | Main pipeline used for the paper's results: time-delay embedding (15 lags), multitaper tensor (FieldTrip), Bayesian nonnegative CP Gibbs sampler (rank 3, 3 runs per control), relabeling, valid-run reruns. See `matlab/README_pipeline.txt`. |
| `python/` | Burst detection and Tables II–III (`burst_detection_final.py`), all paper figures, and the additional analyses (Python reimplementation of the sampler in `lib.py`). **Run every script from inside this folder**; scripts share intermediate files (`*.pkl`) written here. |
| `hmm_comparison/` | Comparison with the osl-dynamics TDE-HMM. |
| `replication_control/` | Control for the lag mode: time-shifted copies vs unshifted replicated copies. |
| `credible_intervals/` | Long Gibbs chains and posterior credible intervals of the burst metrics (Appendix B.4). |
| `junctions/` | Bursts relative to concatenation junctions between epochs. Needs the source files and a private subject map (not included). |
| `outputs/` | Text outputs of the scripts, as reported in the paper: `valid_rerun/` (analyses of the Python chains under the valid-run rule; the versions in the paper), `analyses/` (analyses of the MATLAB results, and first versions of the chain analyses kept for reference), one folder per separate study, and the rerun log. `outputs/README.md` lists which script wrote each file and where it is used. |
| `fig/` | The nine figures of the paper. |

## Data

The EEG data of the participants are **not included**. They were recorded at Trinity College Dublin
under ethical approval (Beaumont Hospital Ethics Committee, ref. 13/102; Tallaght University Hospital /
St James's Hospital Joint Research Ethics Committee, 2014 Chairman's Action 7) and cannot be shared
publicly. Requests for access should be addressed to the corresponding author and are subject to
the approvals above.

The scripts expect the MATLAB pipeline output (`control_XX_tde15_results.mat`, one per control) in
`results_tde15/` at the top level of the repository (git-ignored), or in the folder given by the
`RESULTS_DIR` environment variable for `burst_detection_final.py`.

## Requirements

* MATLAB R2018b or newer, [FieldTrip](https://www.fieldtriptoolbox.org/), [Tensor Toolbox](https://www.tensortoolbox.org/) v3.6 or newer.
  `rtnorm.m` (truncated Gaussian sampler by V. Mazet, GPL-2) must be downloaded separately, see
  [THIRD_PARTY.md](THIRD_PARTY.md). The Statistics Toolbox is optional (`matlab/stats_fallback/`).
  The files in `matlab/` were checked in R2024b with FieldTrip 20241025 and Tensor Toolbox v3.6; the
  checks are listed at the end of `matlab/README_pipeline.txt`.
* Python 3.10 or newer (3.13 was used) with the packages in `requirements.txt`. The HMM comparison additionally needs
  [osl-dynamics](https://github.com/OHBA-analysis/osl-dynamics) (2.3.0 was used, with TensorFlow 2.19).

## Reproducing the paper

### 1. Decomposition (MATLAB)
Set the paths at the top of `matlab/run_tde15_pipeline.m` and run it. It writes
`control_XX_tde15_results.mat` for controls 1–23. Runs that do not reach burn-in and the stopping
rule within 500 iterations are rerun with `matlab/rerun_failed.m` (new seeds 2000·c + 10·r + k).

### 2. Burst metrics (Tables II and III) and threshold
```
cd python
python burst_detection_final.py        # burst_metrics_per_control.csv (Table II), burst_metrics_group_summary.csv (Table III)
```

### 3. Figures (all written to `fig/`)
| Figure | Script(s), in order |
|---|---|
| Fig. 1 pipeline overview | `fig1.py`, then `pipe.py` |
| Fig. 2 time–frequency power, control 1 | `fig1.py`, then `fig1b.py` |
| Figs. 3–6 spectra, activation, waveforms | `figs_main.py` |
| Fig. 7 comparison with two-way baselines | `sim.py A 1,2`, `sim.py A 3`, `sim.py B 1,2,3,4,5`, `sim.py B 6,7,8,9,10`, `rerun_invalid.py sims`; `real.py 0`, `real.py 1`, `real2.py`, `rerun_invalid.py nolag_real`, `realcmp_v.py`; then `cmpfig_v.py` |
| Fig. B1 run agreement, Fig. B2 threshold calibration | `agree.py`, `thresh.py`, then `figs_c10.py` |

### 4. Additional analyses (`python/`)
Scripts that run Gibbs chains take from minutes to several hours. Every chain follows the valid-run
rule through `rerun_invalid.py <stage>`; the `_v` scripts analyse the valid chains and are the
versions reported in the paper.

| Analysis in the paper | Chains | Analysis |
|---|---|---|
| Python reimplementation vs MATLAB (also writes `Y_c01.npy` for `lik.py`, `prior.py`, `scale.py`) | `val.py` | – |
| Maximum-likelihood CP comparison | `mlcp.py` (fits; the summary it prints is superseded) | `mlcmp.py` |
| Simulation benchmark and null conditions (Appendix A) | `bench_gen.py`, `rerun_invalid.py bench` | `bench_an_v.py`, `bench_all_v.py` (all-component option), `durcorr_v.py`, `nullrate_v.py` |
| Phase-randomised surrogates | `surr.py`, `surr5.py`, `rerun_invalid.py surr` | `surr_an5_v.py`, `allbeta_surr_v.py`, `single59_surr_v.py` |
| No-lag Bayesian model and TF-NMF on the real data | `real.py 0`, `real.py 1`, `real2.py`, `rerun_invalid.py nolag_real` | `realcmp_v.py`, `smooth_v.py` (lag mode vs moving average) |
| Likelihood sensitivity (lags, grid, sqrt power) | `sens.py`, `rerun_invalid.py sens` | `sens_an_v.py`, `sqrt_best_v.py` |
| Relabeling: label switching within runs (Appendix A.6) | `relabel_counts.py` (all controls; runs the chains and prints the counts), `rerun_invalid.py relabel` (controls 14 and 20) | `relabel.py` (also agreement across the MATLAB runs) |
| Cross-chain diagnostics (Appendix B.1, Table B1) | `diag.py`, `rerun_invalid.py diag`, `merge_diag.py` | `diag_an_v.py`, then `diag_table.py` (Table B1), `draws13v200.py`, `tau_lambda_check.py` |
| Burn-in, priors, likelihood, scaling, local modes | `burnin_test.py` runs its own chains; `prior.py`, `lik.py`, `scale.py` need `val.py` first | `burnin_test.py`, `prior.py`, `lik.py`, `scale.py`, `mode_fit.py` |
| All-beta alternative selection rule | – | `allbeta.py`, `allbeta_real.py`, `allbeta_table.py` (Table III, lower block), `dynamic_range.py` (control 19) |
| Spectral peak checks, band-pass envelope detector, bootstrap of the threshold | – | `peakchk.py`, `vind.py`, `boot.py` |
| Run consistency of the full and no-lag models (Table IV) | `real2.py` | `runs_check.py` |
| Frequency grid of the Python port against FieldTrip's (see the note below) | `freq_grid.py` (one chain per control on each tensor) | `freq_grid.py` |

Superseded first versions, kept because other scripts load parts of them: `bench_an.py`,
`bench_all.py`, `allbeta_surr.py`, `diag_an.py`, `nullrate.py`, `realcmp.py`, `sens_an.py`,
`smooth.py`, `surr_an5.py`, `bench_tex.py`.

### 5. Separate studies
* **TDE-HMM comparison** (`hmm_comparison/`; Appendix A.7 and the TDE-HMM rows of Tables A1–A3):
  ```
  cd python
  python ../hmm_comparison/make_inputs.py ../hmm_comparison/data   # after bench_gen.py and rerun_invalid.py bench
  cd ../hmm_comparison
  python run_hmm.py                        # in the osl-dynamics environment; writes results/
  python run_hmm.py real --states 4 6 8    # writes results_K4/, results_K6/, results_K8/
  python score_hmm.py results              # simulation benchmark
  python strata_hmm.py; python align_check.py
  python real_hmm_v2.py; python real_hmm_K_v2.py; python real_hmm_K2_v2.py   # real data; after python/realcmp_v.py
  ```
* **Lag-mode replication control** (`replication_control/`): `replicate_control.py`, then `analyse.py`
  (after `python/realcmp_v.py`).
* **Credible intervals** (`credible_intervals/`; Appendix B.4): `python long_chains.py 2000 2` (about 2 h on
  2 cores), then `analyse.py`, `check2.py` and `table_b2.py` (Table B2).
* **Concatenation junctions** (`junctions/`): set `LCMV_DIR`, `TDE7_DIR` and `SUBJECT_MAP` and run
  `junctions.py`, then `summarise.py`, from that folder after `python/realcmp_v.py`.

Seeds are fixed throughout (control c, run r: 1000·c + r; MATLAB reruns 2000·c + 10·r + k; Python reruns add 100000·k).
The Python analyses were re-run from a clean clone with the package versions in `requirements.txt`: the tables, the figures and
the text outputs in `outputs/` were reproduced exactly, and the chains tested were bit-identical to the original runs. Other
NumPy/SciPy or BLAS versions may give small numerical differences in the chains.

**Frequencies of the MATLAB and Python tensors.** FieldTrip evaluates the power at the requested
frequencies rounded to the nearest multiple of fs/N, which for the series of the paper (N = 51186 samples)
gives 5.0014 … 40.0009 Hz, at most 0.0025 Hz from 5, 6, …, 40 Hz; these values are stored as `foi` in the
result files. The Python port (`lib.mtmconvol_pow`) uses the nominal 5, 6, …, 40 Hz. At FieldTrip's
frequencies (`lib.fieldtrip_foi`) it reproduces the FieldTrip tensor to rounding error. At the nominal
frequencies the two tensors differ by 0.05% (median relative RMS difference over the 23 controls; at most
0.09%), which does not change the results: with the same seed, the chains on the two tensors had the same
burn-in and stopping iterations in all 23 controls, and over the 21 valid ones the beta activations
correlated at 0.999999 or more, the peak frequency was the same, and the burst counts differed by at most
one (`python/freq_grid.py`, `outputs/analyses/freq_grid.txt`).

## Licence

The code written for this project is released under the MIT licence ([LICENSE](LICENSE)).
Files from other authors keep their own licences; see [THIRD_PARTY.md](THIRD_PARTY.md).

## Citation

See [CITATION.cff](CITATION.cff). Please also cite Yang et al. for the Bayesian nonnegative CP sampler.
