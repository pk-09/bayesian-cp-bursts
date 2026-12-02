MATLAB pipeline (main results of the paper)
==========================================

Input: one file per control with the time-delay-embedded LCMV source signal of the left sensorimotor
hand parcel (Schaefer parcel 14), 256 Hz; row 1 is the source signal. These files are participant
data and are not included.

Steps per control (process_control_tde15.m):
  1. tde_embed.m: time-delay embedding with 15 lags (-7..+7 samples, 54.7 ms window), reproducing
     osl-dynamics time_embed; 7 samples lost at each end; no standardisation.
  2. FieldTrip mtmconvol power: foi 5:1:40 Hz, toi 1:0.01:120 s, single Hanning taper, 5 cycles
     -> lag x frequency x time tensor (15 x 36 x 11901). FieldTrip evaluates the power at the
     requested frequencies rounded to the nearest multiple of fs/N (N = 51186 samples), i.e. at
     5.0014 ... 40.0009 Hz; these values are stored as foi in the output files.
  3. BayesianNNCP_Gibbs: rank 3, ARD off, hyperparameters 1e-6, at most 500 iterations, Geweke
     burn-in and FWSR stopping rule; 3 runs per control (seed 1000*c + r).
  4. Decision-theoretic relabeling of the retained draws of each run (create_component_history.m,
     align_component_history.m, apply_permutations_and_average.m) and posterior means.
  Output: control_XX_tde15_results.mat and control_XX_log.txt.

Runs that do not reach burn-in and the stopping rule within 500 iterations are rerun with
rerun_failed.m (new seeds 2000*c + 10*r + k).

Requirements: MATLAB R2018b or newer, FieldTrip, Tensor Toolbox v3.6+, and rtnorm.m by V. Mazet
(GPL-2, download separately, see ../THIRD_PARTY.md). Without the Statistics and Machine Learning
Toolbox, the base-MATLAB versions of exprnd, gamrnd, tinv and normpdf in stats_fallback/ are used
automatically. Parallel Computing Toolbox only if USE_PARFOR = true.

Usage
  1. Edit the paths at the top of run_tde15_pipeline.m (FieldTrip, Tensor Toolbox, input folder,
     output folder). Put the output in ../results_tde15/ to use the Python scripts unchanged.
  2. Optional: test on one control first by setting CONTROLS = 1.
  3. Run run_tde15_pipeline.m. Finished controls are skipped on restart; USE_PARFOR = true runs
     controls in parallel.
  4. Then: cd ../python && python burst_detection_final.py

Files
  BayesianNNCP_Gibbs.m, Probability_draw.m, lyRMSE.m, ktensor_r.m   Zecan Yang (MIT), sampler;
      BayesianNNCP_Gibbs.m modified to store burnin_used and final_iter_used
  khatrirao_fast.m       MATLAB Tensor Toolbox (Sandia, BSD 2-Clause)
  kr.m                   Khatri-Rao product used by khatrirao_fast.m (not in Tensor Toolbox v3.8)
  tde_embed.m            time-delay embedding
  process_control_tde15.m, run_tde15_pipeline.m, rerun_failed.m   pipeline drivers
  create_component_history.m, align_component_history.m, apply_permutations_and_average.m
                         relabeling (Stephens 2000, Algorithm 1, single-step variant)
  stats_fallback/        base-MATLAB replacements for Statistics Toolbox functions

Checks of the files in this folder
  Carried out in MATLAB R2024b (macOS, Apple silicon) with FieldTrip 20241025 and Tensor Toolbox
  v3.6, on the files as they are in this folder. The Gibbs runs on the real data were not repeated.
  - Code analyzer: all files parse without errors; the class file loads.
  - tde_embed.m reproduces the embedded series of the original runs: every sample in controls 1,
    14 and 23 (whose result files were at hand), and a set of test samples and the sum of squares
    (to 1e-15) in the other 20 controls.
  - The FieldTrip tensor of every control agrees with an independent implementation of the same
    transform (../python/lib.py, mtmconvol_pow at the frequencies stored as foi) to rounding error:
    relative difference at most 4e-14 in the sum, the maximum and 60 test entries of each of the
    23 tensors. For controls 1, 14 and 23 the stored foi and toi equal the recomputed ones exactly,
    and the correlation between the stored run-1 model and the whole recomputed tensor equals the
    one computed in Python to 10 decimals.
  - Sampler and relabeling, called as in process_control_tde15.m, on a simulated nonnegative
    rank-3 tensor (7 x 20 x 250, noise SD 0.25): three runs met the burn-in and stopping criteria
    (burn-in 120, 120 and 190, 13 draws each), fit RMSE 0.2463, the same as the Python sampler
    (12 seeds), and reconstructions within 0.6% RMS of the Python posterior mean, which is the
    spread between Python seeds. The burn-in and stopping rule of the Python port, applied to the
    chains of tau and lambda of the MATLAB runs, gave the same burn-in and stopping iterations.
  - Relabeling: with 1 or 3 of the 13 draws of a run permuted on purpose, the aligned posterior
    mean was identical to the one without permutation.
  - stats_fallback: tinv and normpdf agree with the toolbox functions to 1e-14; exprnd and gamrnd
    (including its Marsaglia-Tsang branch, used only if randg is missing) have the correct means
    and variances; the sampler run with the fallbacks only met the criteria with the same fit.
  - rtnorm.m (downloaded separately): sample means within 0.4% of the exact truncated-normal means.
  Speed: 1.4 s per Gibbs iteration on the 15 x 36 x 11901 tensor, i.e. about 3 to 5 minutes for a
  run that stops after 120 to 200 iterations and 12 minutes for a run that reaches 500.
  A seed reproduces a chain exactly only with the same random-number functions (with the same
  seed, the Marsaglia-Tsang branch of the fallback gamrnd gave a different chain from randg) and
  possibly only with the same MATLAB release.
