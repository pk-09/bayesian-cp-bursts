%% rerun_failed.m
% Reruns the Gibbs runs in which the burn-in criterion was not met within
% S.run_max_iter iterations, with new seeds, until burn-in is detected AND the
% FWSR stopping criterion is reached (final iteration < S.run_max_iter).
%
% Runs to redo (control, run): 13-2, 14-1, 17-3.
% Everything else is identical to process_control_tde15.m: same tensor (rebuilt
% from the embedded_data saved in the results file, same FieldTrip settings),
% same sampler, same relabeling. Only the failed run is replaced; the other two
% runs of each control are left untouched.
%
% For each control the original results file is first copied to
%   <control>_tde15_results_original.mat
% and the updated file stores, in addition to the original variables,
%   run_seed      : seed used for each of the 3 runs
%   rerun_log     : struct with the seeds tried and the outcome of every attempt

clear; clc;

%% ---- paths (same as run_tde15_pipeline.m; check these) ----------------------
FIELDTRIP_DIR = '/path/to/fieldtrip';
TENSOR_TB_DIR = '/path/to/tensor_toolbox';
CODE_DIR      = fileparts(mfilename('fullpath'));
S.out_dir     = fullfile(getenv('HOME'), 'results_tde15');   % folder with control_XX_tde15_results.mat

%% ---- settings (unchanged) ------------------------------------------------------
S.fs           = 256;
S.max_rank     = 3;
S.run_max_iter = 500;
FAILED         = [13 2; 14 1; 17 3];   % [control run]
MAX_ATTEMPTS   = 10;

%% ---- setup ----------------------------------------------------------------------
addpath(FIELDTRIP_DIR); ft_defaults;
addpath(TENSOR_TB_DIR);
addpath(CODE_DIR);
if isempty(which('exprnd')), addpath(fullfile(CODE_DIR, 'stats_fallback')); end

for c = unique(FAILED(:, 1))'
    name = sprintf('control_%02d', c);
    f = fullfile(S.out_dir, [name '_tde15_results.mat']);
    fb = fullfile(S.out_dir, [name '_tde15_results_original.mat']);
    if ~exist(fb, 'file'), copyfile(f, fb); end
    R = load(fb);                               % always start from the original file
    fprintf('==== %s ====\n', name);

    % ---- tensor, exactly as in process_control_tde15.m
    E = R.embedded_data; n_emb = size(E, 1); n = size(E, 2);
    data = struct('fsample', S.fs);
    data.time  = {(0:n-1) / S.fs};
    data.trial = {E};
    data.label = arrayfun(@(i) sprintf('Channel %d', i), (1:n_emb)', 'UniformOutput', false);
    cfg = [];
    cfg.trials = 1; cfg.output = 'pow'; cfg.channel = data.label; cfg.method = 'mtmconvol';
    cfg.foi = 5:1:40; cfg.toi = 1:0.01:120; cfg.taper = 'hanning'; cfg.t_ftimwin = 5 ./ cfg.foi;
    TFR = ft_freqanalysis(cfg, data);
    tensor_data = double(TFR.powspctrm);
    assert(~any(isnan(tensor_data(:))), 'NaNs in the power tensor');
    assert(isequal(size(tensor_data, 3), size(R.time_f, 1)), 'Tensor does not match the saved results');

    Map = ones(size(tensor_data));
    hyper = struct('alpha_tau_0', 1e-6, 'beta_tau_0', 1e-6, 'alpha_lambda_0', 1e-6, ...
                   'beta_lambda_0', 1e-6, 'NoiseT', 0, 'DIMRED', false);
    hyper.orgTensor = tensor_data;

    run_seed = 1000 * c + (1:3)';
    rerun_log = struct('run', {}, 'seed', {}, 'burnin', {}, 'final_iter', {}, 'success', {});

    for r = FAILED(FAILED(:, 1) == c, 2)'
        ok = false;
        for k = 1:MAX_ATTEMPTS
            seed = 2000 * c + 10 * r + k;
            rng(seed, 'twister');
            fprintf('---- %s, run %d, attempt %d (seed %d) ----\n', name, r, k, seed);
            model = BayesianNNCP_Gibbs(tensor_data, Map, S.max_rank, false, hyper);
            model = model.initialize();
            model = model.run(S.run_max_iter);
            b = model.burnin_used; e = model.final_iter_used;
            ok = e < S.run_max_iter;            % FWSR stop reached => burn-in detected and converged
            rerun_log(end + 1) = struct('run', r, 'seed', seed, 'burnin', b, 'final_iter', e, 'success', ok); %#ok<SAGROW>
            fprintf('   burn-in %d, final iteration %d -> %s\n', b, e, string(ok));
            if ok, break; end
        end
        if ~ok
            warning('%s run %d: no successful run in %d attempts; original run kept', name, r, MAX_ATTEMPTS);
            continue
        end
        fh = model.Factors_history;
        Hist = create_component_history(fh, b, e);
        [sample_perm, ~] = align_component_history(Hist, S.max_rank);
        am = apply_permutations_and_average(fh(b:e, :), sample_perm);
        R.lag_f(:, :, r) = am{1}; R.freq_f(:, :, r) = am{2}; R.time_f(:, :, r) = am{3};
        R.burnin_used(r) = b; R.final_iter(r) = e; run_seed(r) = seed;
    end

    R.run_seed = run_seed; R.rerun_log = rerun_log;
    save(f, '-struct', 'R', '-v7');
    fprintf('Saved %s (original kept as %s)\n', f, fb);
    disp(struct2table(rerun_log));
end
fprintf('All done.\n');
