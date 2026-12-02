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
| `python/` | Burst detection and Tables I–II (`burst_detection_final.py`), all paper figures, and the additional analyses (Python reimplementation of the sampler in `lib.py`). **Run every script from inside this folder**; scripts share intermediate files (`*.pkl`) written here. |
| `hmm_comparison/` | Comparison with the osl-dynamics TDE-HMM. |
| `replication_control/` | Control for the lag mode: time-shifted copies vs unshifted replicated copies. |
| `credible_intervals/` | Long Gibbs chains and posterior credible intervals of the burst metrics (Appendix B.4). |
| `junctions/` | Bursts relative to concatenation junctions between epochs. Needs the source files and a private subject map (not included). |
| `outputs/` | Text outputs of the analyses as reported in the paper (`valid_rerun/` = final versions under the valid-run rule; `analyses/` = earlier runs, kept for reference) and the rerun log. |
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
* Python 3.10+ with the packages in `requirements.txt`. The HMM comparison additionally needs
  [osl-dynamics](https://github.com/OHBA-analysis/osl-dynamics) (2.3.0 was used, with TensorFlow 2.19).

## Reproducing the paper

### 1. Decomposition (MATLAB)
Set the paths at the top of `matlab/run_tde15_pipeline.m` and run it. It writes
`control_XX_tde15_results.mat` for controls 1–23. Runs that do not reach burn-in and the stopping
rule within 500 iterations are rerun with `matlab/rerun_failed.m` (new seeds 2000·c + 10·r + k).

### 2. Burst metrics, Tables I–II and threshold
```
cd python
python burst_detection_final.py        # table1_per_control.csv, table2_group_summary.csv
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
| Maximum-likelihood CP comparison | `mlcp.py` | `mlcmp.py` |
| Simulation benchmark and null conditions (Appendix A) | `bench_gen.py`, `rerun_invalid.py bench` | `bench_an_v.py`, `bench_all_v.py` (all-component option), `durcorr_v.py`, `nullrate_v.py` |
| Phase-randomised surrogates | `surr.py`, `surr5.py`, `rerun_invalid.py surr` | `surr_an5_v.py`, `allbeta_surr_v.py`, `single59_surr_v.py` |
| No-lag Bayesian model and TF-NMF on the real data | `real.py 0`, `real.py 1`, `real2.py`, `rerun_invalid.py nolag_real` | `realcmp_v.py`, `smooth_v.py` (lag mode vs moving average) |
| Likelihood sensitivity (lags, grid, sqrt power) | `sens.py`, `rerun_invalid.py sens` | `sens_an_v.py`, `sqrt_best_v.py` |
| Relabeling | `relabel.py`, `rerun_invalid.py relabel` | `relabel_counts.py` |
| Cross-chain diagnostics (Appendix B.1, Table B1) | `diag.py`, `rerun_invalid.py diag`, `merge_diag.py` | `diag_an_v.py`, `diag_table.py`, `draws13v200.py`, `tau_lambda_check.py` |
| Burn-in, priors, likelihood, scaling, local modes | – | `burnin_test.py`, `prior.py`, `lik.py`, `scale.py`, `mode_fit.py`, `mlcp.py` |
| All-beta alternative selection rule | – | `allbeta.py`, `allbeta_real.py`, `allbeta_table.py` |
| Peak checks, run consistency, Vinding-style metrics, junctions within data, bootstrap | – | `peakchk.py`, `runs_check.py`, `vind.py`, `junc.py`, `boot.py` |

Superseded first versions, kept because other scripts load parts of them: `bench_an.py`,
`bench_all.py`, `allbeta_surr.py`, `diag_an.py`, `nullrate.py`, `realcmp.py`, `sens_an.py`,
`smooth.py`, `surr_an5.py`, `bench_tex.py`.

### 5. Separate studies
* **TDE-HMM comparison** (`hmm_comparison/`): `make_inputs.py` → `run_hmm.py` (in the osl-dynamics
  environment) → `score_hmm.py`, `real_hmm_v2.py`, `real_hmm_K_v2.py`, `real_hmm_K2_v2.py`, `strata_hmm.py`.
* **Lag-mode replication control** (`replication_control/`): `replicate_control.py`, then `analyse.py`.
* **Credible intervals** (`credible_intervals/`): `python long_chains.py 2000 2` (about 2 h on 2 cores),
  then `analyse.py` and `check2.py` (Appendix B.4, Table B2).
* **Concatenation junctions** (`junctions/`): set `LCMV_DIR`, `TDE7_DIR` and `SUBJECT_MAP` and run
  `junctions.py` from that folder after `python/realcmp_v.py`.

Seeds are fixed throughout (control c, run r: 1000·c + r; MATLAB reruns 2000·c + 10·r + k; Python reruns add 100000·k), so the chains are reproducible.

## Licence

The code written for this project is released under the MIT licence ([LICENSE](LICENSE)).
Files from other authors keep their own licences; see [THIRD_PARTY.md](THIRD_PARTY.md).

## Citation

See [CITATION.cff](CITATION.cff). Please also cite Yang et al. for the Bayesian nonnegative CP sampler.
