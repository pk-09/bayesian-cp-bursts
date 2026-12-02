# Outputs

Output of the analysis scripts, as used for the paper. Each file is the standard output of the script named
in the tables below, or a file written by it. Re-running the analysis scripts from a clean clone, on the
original chain outputs, reproduced these files exactly; the scripts that run Gibbs chains were checked on a
subset of their chains, which were bit-identical to the original runs.

## `analyses/`: analyses of the MATLAB decompositions

| File | Script (`python/`) | Used for |
|---|---|---|
| `agree.txt` | `agree.py` | Agreement between runs (Appendix B.2, Fig. B1) |
| `thresh.txt` | `thresh.py` | Threshold calibration, leave-one-out and split-half checks, Hilbert-envelope comparison (Appendix B.3, Fig. B2) |
| `boot.txt` | `boot.py` | Bootstrap interval of the threshold multiplier |
| `peakchk.txt` | `peakchk.py` | Spectral peak and width of the selected component in every control |
| `allbeta.txt` | `allbeta.py` | All-beta alternative: components per control and event rates |
| `dynamic_range.txt` | `dynamic_range.py` | Dynamic range of the beta activation (control 19) |
| `runs_check.txt` | `runs_check.py` | Burn-in and stopping iterations, agreement of the three runs, full and no-lag models (Table IV) |
| `mode_fit.txt` | `mode_fit.py` | Fit of the two solutions in controls 2 and 14 (Appendix A.6) |
| `scale.txt` | `scale.py` | Scale of the factors within and across runs; scale-invariant activation |
| `prior.txt`, `lik.txt` | `prior.py`, `lik.py` | Influence of the priors; working likelihood |
| `mlcmp.txt` | `mlcmp.py` (after `mlcp.py`) | Maximum-likelihood nonnegative CP against the posterior means |
| `burnin_test.txt` | `burnin_test.py` | Burn-in behaviour of the runs that had to be rerun |
| `vind.txt` | `vind.py` | Band-pass envelope detector on the real data |
| `freq_grid.txt` | `freq_grid.py` | Python tensor at the nominal frequencies against FieldTrip's frequency grid (not in the paper; see the main README) |

First versions of the analyses of the Python chains, before the valid-run rule was applied to every chain,
kept for reference only (the paper uses the `_v` versions in `valid_rerun/`): `bench_an.txt`,
`bench_all_results.csv`, `diag_an.txt`, `realcmp.txt`, `sens_an.txt`, `smooth.txt`, `surr_an5.txt`,
`allbeta_real_and_surr.txt`.

## `valid_rerun/`: analyses of the Python chains under the valid-run rule (versions in the paper)

| File | Script (`python/`) | Used for |
|---|---|---|
| `rerun_*.txt`, `../rerun_log.tsv` | `rerun_invalid.py <stage>` | Every attempt of every rerun chain (unit, attempt, seed, burn-in, stop, valid) |
| `bench_an_v.txt`, `bench_results_v.csv`, `bench_strata_v.csv` | `bench_an_v.py` | Simulation benchmark (Tables A1–A3) |
| `bench_all_results_v.csv` | `bench_all_v.py` | Benchmark with events from all beta-peaked components |
| `nullrate_v.txt` | `nullrate_v.py` | Null conditions at 4.1 times the median (Table A3) |
| `durcorr_v.txt` | `durcorr_v.py` | Detected against true burst duration |
| `surr_an5_v.txt`, `surr5_stats_v.json` | `surr_an5_v.py` | Real data against phase-randomized surrogates (Table A4) |
| `allbeta_surr_v.txt`, `single59_surr_v.txt` | `allbeta_surr_v.py`, `single59_surr_v.py` | Surrogate test of the all-beta alternative |
| `allbeta_table.txt` | `allbeta_table.py` | All-beta alternative on the real data (Table III, lower block) |
| `realcmp_v.txt` | `realcmp_v.py` | Full method against the no-lag model and TF-NMF (Table IV) |
| `smooth_v.txt` | `smooth_v.py` | Lag mode as temporal smoothing of the no-lag activation |
| `sens_an_v.txt`, `sens_stats_v.json`, `sqrt_best_v.txt` | `sens_an_v.py`, `sqrt_best_v.py` | Sensitivity to time grid, number of lags and scale of the data (Table A5) |
| `relabel_counts.txt` | `relabel_counts.py` | Label switching within runs (Appendix A.6; controls 14 and 20 are replaced by `rerun_relabel.txt`) |
| `diag_an_v.txt`, `diag_table.txt` | `diag_an_v.py`, `diag_table.py` | Cross-chain diagnostics (Appendix B.1, Table B1) |
| `draws13v200.txt`, `tau_lambda_check.txt` | `draws13v200.py`, `tau_lambda_check.py` | 13 against 200 draws; noise precision and prior rates |

## Separate studies

| Folder | Scripts | Used for |
|---|---|---|
| `hmm_comparison/` | `score_hmm.py`, `strata_hmm.py`, `align_check.py` (simulations); `real_hmm_v2.py`, `real_hmm_K_v2.py`, `real_hmm_K2_v2.py` (real data) | TDE-HMM comparison (Appendix A.7, TDE-HMM rows of Tables A1–A3) |
| `replication_control/analyse.txt` | `replication_control/analyse.py` | Lag mode against unshifted replicated copies (Section VII-E, note to Table IV) |
| `credible_intervals/` | `analyse.py`, `check2.py`, `table_b2.py` | Credible intervals of the burst metrics (Appendix B.4, Table B2) |
| `junctions/junctions_summary.txt` | `junctions/summarise.py` (after `junctions.py`) | Bursts at concatenation junctions (Section VII-A) |
