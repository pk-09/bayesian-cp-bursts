function process_control_tde15(c, S)
% PROCESS_CONTROL_TDE15  Tensor construction + 3 Gibbs runs + relabeling for one control.
%
% Same steps as Bursts_cpbnntd.m / decision_theoretic_based_aligner.m, with
% S.n_emb embeddings instead of 7, run in batch:
%   1. source signal  = rebuilt from the existing control_XX_tde.mat (256 Hz, 200 s)
%   2. time-delay embedding with S.n_emb lags (tde_embed.m = osl-dynamics time_embed)
%   3. FieldTrip mtmconvol power, foi 5:1:40 Hz, toi 1:0.01:120 s, Hanning, 5 cycles
%   4. tensor = lags x freqs x time
%   5. BayesianNNCP_Gibbs, rank 3, ARD false, DIMRED false, hyperparameters 1e-6, 500 iterations max
%   6. relabel the retained samples (burn-in .. FWSR stop) and average them per run
% Saves one -v7 .mat per control in S.out_dir.

name = sprintf('control_%02d', c);
out_file = fullfile(S.out_dir, [name '_tde15_results.mat']);
if exist(out_file, 'file')
    fprintf('%s already done, skipping\n', name);
    return
end
diary(fullfile(S.out_dir, [name '_log.txt']));
fprintf('==== %s ====\n', name);

% ---- 1-2. source signal and embedding
% The old files are osl-dynamics time_embed output with 7 lags: row 1 is the
% most advanced copy x(7:N), the last row the most delayed x(1:N-6). Rebuild the
% full source signal x(1:N) and check that re-embedding it with 7 lags gives
% the old file exactly, so the 15-lag embedding follows the same osl logic.
src = load(fullfile(S.tde7_dir, [name '_tde.mat']));
E7 = double(src.embedded_data);
n7 = size(E7, 1);
x = [E7(n7, 1:n7-1), E7(1, :)];
assert(max(abs(tde_embed(x, n7) - E7), [], 'all') < 1e-9, ...
    'Re-embedding the source signal does not reproduce the 7-lag file');
fprintf('Source signal: %d samples (%.1f s)\n', numel(x), numel(x) / S.fs);
embedded_data = tde_embed(x, S.n_emb);

% ---- 3. FieldTrip time-frequency power (same cfg as Bursts_cpbnntd.m)
n = size(embedded_data, 2);
data = struct();
data.fsample = S.fs;
data.time    = {(0:n-1) / S.fs};
data.trial   = {embedded_data};
data.label   = arrayfun(@(i) sprintf('Channel %d', i), (1:S.n_emb)', 'UniformOutput', false);

cfg = [];
cfg.trials    = 1;
cfg.output    = 'pow';
cfg.channel   = data.label;
cfg.method    = 'mtmconvol';
cfg.foi       = 5:1:40;
cfg.toi       = 1:0.01:120;
cfg.taper     = 'hanning';
cfg.t_ftimwin = 5 ./ cfg.foi;
TFR = ft_freqanalysis(cfg, data);

tensor_data = double(TFR.powspctrm);           % lags x freqs x time
assert(~any(isnan(tensor_data(:))), 'NaNs in the power tensor');
foi = TFR.freq(:);
toi = TFR.time(:);
fprintf('Tensor size: %s\n', mat2str(size(tensor_data)));

% ---- 4-6. Gibbs runs
Map = ones(size(tensor_data));
hyper = struct();
hyper.alpha_tau_0    = 1e-6;
hyper.beta_tau_0     = 1e-6;
hyper.alpha_lambda_0 = 1e-6;
hyper.beta_lambda_0  = 1e-6;
hyper.orgTensor      = tensor_data;
hyper.NoiseT         = 0;          % stored but not used by the sampler
hyper.DIMRED         = false;

R = S.max_rank;
lag_f  = zeros(S.n_emb, R, S.n_runs);
freq_f = zeros(numel(foi), R, S.n_runs);
time_f = zeros(numel(toi), R, S.n_runs);
burnin_used = zeros(S.n_runs, 1);
final_iter  = zeros(S.n_runs, 1);

for r = 1:S.n_runs
    rng(1000 * c + r, 'twister');
    fprintf('---- %s, run %d ----\n', name, r);
    model = BayesianNNCP_Gibbs(tensor_data, Map, R, false, hyper);
    model = model.initialize();
    model = model.run(S.run_max_iter);

    b = model.burnin_used;
    e = model.final_iter_used;
    fh = model.Factors_history;

    Hist = create_component_history(fh, b, e);
    [sample_perm, ~] = align_component_history(Hist, R);
    am = apply_permutations_and_average(fh(b:e, :), sample_perm);

    lag_f(:, :, r)  = am{1};
    freq_f(:, :, r) = am{2};
    time_f(:, :, r) = am{3};
    burnin_used(r)  = b;
    final_iter(r)   = e;
    fprintf('Run %d: retained samples %d:%d (FWSR stop %s)\n', r, b, e, ...
        mat2str(e < S.run_max_iter));
end

n_emb = S.n_emb; %#ok<NASGU>
run_max_iter = S.run_max_iter; %#ok<NASGU>
save(out_file, 'lag_f', 'freq_f', 'time_f', 'burnin_used', 'final_iter', ...
    'foi', 'toi', 'embedded_data', 'n_emb', 'run_max_iter', '-v7');
fprintf('Saved %s\n', out_file);
diary off;
end
