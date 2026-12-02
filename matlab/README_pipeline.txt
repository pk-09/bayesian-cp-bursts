MATLAB pipeline (main results of the paper)
==========================================

Input: one file per control with the time-delay-embedded LCMV source signal of the left sensorimotor
hand parcel (Schaefer parcel 14), 256 Hz; row 1 is the source signal. These files are participant
data and are not included.

Steps per control (process_control_tde15.m):
  1. tde_embed.m: time-delay embedding with 15 lags (-7..+7 samples, 54.7 ms window), reproducing
     osl-dynamics time_embed; 7 samples lost at each end; no standardisation.
  2. FieldTrip mtmconvol power: foi 5:1:40 Hz, toi 1:0.01:120 s, single Hanning taper, 5 cycles
     -> lag x frequency x time tensor (15 x 36 x 11901).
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
