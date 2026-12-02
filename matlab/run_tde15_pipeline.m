%% run_tde15_pipeline.m
% Reruns the tensor decomposition for the 23 controls with 15 time-delay
% embeddings (osl-dynamics time_embed logic: lags -7..+7 samples, a 54.7 ms
% window at 256 Hz) instead of 7.
% Everything else is unchanged from Bursts_cpbnntd.m and
% decision_theoretic_based_aligner.m.
%
% Output: one <control>_tde15_results.mat per control in S.out_dir, then run
%   python burst_detection_final.py
% with INPUT_FORMAT = "tde15" and RESULTS_DIR pointing to S.out_dir.

clear; clc;

%% ---- EDIT THESE PATHS ----------------------------------------------------
FIELDTRIP_DIR = '/path/to/fieldtrip-20241025';
TENSOR_TB_DIR = '/path/to/tensor_toolbox-v3.6';
CODE_DIR      = fileparts(mfilename('fullpath'));    % this folder
S.tde7_dir    = '/path/to/TDE_dat__30controls';      % existing files; row 1 = source signal
S.out_dir     = '/path/to/results_tde15';

%% ---- settings --------------------------------------------------------------
S.n_emb        = 15;
S.fs           = 256;
S.n_runs       = 3;
S.max_rank     = 3;
S.run_max_iter = 500;
CONTROLS       = 1:23; if ~isempty(getenv('CONTROLS')), CONTROLS = str2num(getenv('CONTROLS')); end
USE_PARFOR     = false;   % true: one control per worker (needs Parallel Computing Toolbox)

%% ---- setup -----------------------------------------------------------------
addpath(FIELDTRIP_DIR); ft_defaults;
addpath(TENSOR_TB_DIR);
addpath(CODE_DIR);
if isempty(which('exprnd')), addpath(fullfile(CODE_DIR, 'stats_fallback')); fprintf('Statistics Toolbox not found: using stats_fallback\n'); end
if ~exist(S.out_dir, 'dir'), mkdir(S.out_dir); end

%% ---- run -------------------------------------------------------------------
t0 = tic;
if USE_PARFOR
    delete(gcp("nocreate")); parpool("Processes", 16);
    parfor k = 1:numel(CONTROLS)
        process_control_tde15(CONTROLS(k), S);
    end
else
    for k = 1:numel(CONTROLS)
        process_control_tde15(CONTROLS(k), S);
    end
end
fprintf('All done in %.1f min\n', toc(t0) / 60);
