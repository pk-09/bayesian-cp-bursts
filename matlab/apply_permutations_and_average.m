function aligned_means = apply_permutations_and_average(final_hist, sample_perm)
% Copied unchanged from decision_theoretic_based_aligner.m so it can be called from the batch driver.
% final_hist: {427 x 3} cell array of factor matrices
% sample_perm: 427 x 5 permutation matrix  
% Returns: aligned_means {1 x 3} cell array of averaged factor matrices

N_samples = size(final_hist, 1);
N_modes = size(final_hist, 2);
K = size(sample_perm, 2);  % 5 components

% Pre-allocate sums for each mode
mode_dims = zeros(N_modes, 1);
for n = 1:N_modes
    mode_dims(n) = size(final_hist{1, n}, 1);  % I_n
end

sum_factors = cell(1, N_modes);
for n = 1:N_modes
    sum_factors{n} = zeros(mode_dims(n), K);
end

% 1. Apply permutations + accumulate sums
fprintf('Applying permutations to %d samples...\n', N_samples);
for s = 1:N_samples
    perm_s = sample_perm(s, :);  % Permutation for sample s
    
    for n = 1:N_modes
        A_orig = final_hist{s, n};  % I_n x K
        
        % APPLY PERMUTATION: reorder columns
        A_aligned = A_orig(:, perm_s);
        
        % Add to running sum
        sum_factors{n} = sum_factors{n} + A_aligned;
    end
end

% 2. Compute posterior means (average across samples)
aligned_means = cell(1, N_modes);
for n = 1:N_modes
    aligned_means{n} = sum_factors{n} / N_samples;
end

% fprintf('SUCCESS: Created %d aligned mean factor matrices\n', N_modes);
% fprintf('Mode sizes: ');
% fprintf('[%d x %d] ', size(aligned_means{1}), size(aligned_means{2}), size(aligned_means{3}));
% fprintf('\n');
end
