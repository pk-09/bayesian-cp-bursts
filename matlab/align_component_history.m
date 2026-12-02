function [sample_perm, best_global_perm] = align_component_history(fac_hist, K)
% Copied unchanged from decision_theoretic_based_aligner.m so it can be called from the batch driver.
% fac_hist: {N_samples x K} cell array where fac_hist{s,r} = concatenated r-th column vector
% Returns: sample_perm (N_samples x K), best_global_perm (1 x K)

N_samples = size(fac_hist, 1);
vec_length = length(fac_hist{1,1});  % Reference length from first sample

if nargin < 2
    K = size(fac_hist, 2);
end

% All possible permutations (K! x K)
all_perms = perms(1:K);

% 1. Compute POSTERIOR MEAN and STD for each component r across samples
fprintf('Computing posterior statistics for %d components...\n', K);
mu = zeros(vec_length, K);  % mean vector per component
sigma = zeros(vec_length, K);  % std vector per component (diagonal approx)

for r = 1:K
    samples_r = zeros(vec_length, N_samples);
    for s = 1:N_samples
        vec = fac_hist{s, r};
        samples_r(1:min(vec_length, length(vec)), s) = vec(1:min(vec_length, length(vec)));
    end
    mu(:, r) = mean(samples_r, 2);
    sigma(:, r) = std(samples_r, 0, 2);
end

% Initialize sample permutations
sample_perm = zeros(N_samples, K);
for s = 1:N_samples
    sample_perm(s, :) = randperm(K);
end

prev_sample_perm = zeros(size(sample_perm));
max_iters = 100;
iter = 0;
stationary = false;

while ~stationary && iter < max_iters
    iter = iter + 1;
    
    % 2. Apply current permutations: align each sample's components
    aligned_samples = cell(N_samples, K);
    for s = 1:N_samples
        for r = 1:K
            orig_r = sample_perm(s, r);
            aligned_samples{s, r} = fac_hist{s, orig_r};
        end
    end
    
    % 3. Find best global permutation (min total NLL)
    best_global_loss = Inf;
    best_global_perm = 1:K;
    
    for idx = 1:size(all_perms, 1)
        perm = all_perms(idx, :);
        loss = 0;
        
        % For this global perm, compute NLL for ALL samples
        for s = 1:N_samples
            for r = 1:K
                % Get aligned sample's r-th component, then apply global perm
                sample_vec = aligned_samples{s, r}(1:vec_length);  % Truncate to reference length
                target_mu = mu(:, perm(r));
                target_sigma = sigma(:, perm(r));
                
                % Multivariate Gaussian NLL (diagonal covariance)
                loss = loss + 0.5 * vec_length * log(2*pi) + ...
                              sum(log(target_sigma)) + ...
                              sum((sample_vec - target_mu).^2 ./ (2 * target_sigma.^2));
            end
        end
        
        if loss < best_global_loss
            best_global_loss = loss;
            best_global_perm = perm;
        end
    end
    
    % 4. For each sample, find best permutation aligning to global reference
    for s = 1:N_samples
        min_loss = Inf;
        min_perm = sample_perm(s, :);
        
        for idx = 1:size(all_perms, 1)
            perm = all_perms(idx, :);
            loss = 0;
            
            for r = 1:K
                orig_r = perm(r);
                sample_vec = fac_hist{s, orig_r}(1:vec_length);  % Truncate to reference length
                
                % NLL w.r.t. global reference stats (permuted)
                target_mu = mu(:, best_global_perm(r));
                target_sigma = sigma(:, best_global_perm(r));
                
                loss = loss + 0.5 * vec_length * log(2*pi) + ...
                              sum(log(target_sigma)) + ...
                              sum((sample_vec - target_mu).^2 ./ (2 * target_sigma.^2));
            end
            
            if loss < min_loss
                min_loss = loss;
                min_perm = perm;
            end
        end
        sample_perm(s, :) = min_perm;
    end
    
    % 5. Stationarity check
    if all(all(sample_perm == prev_sample_perm))
        stationary = true;
    else
        prev_sample_perm = sample_perm;
    end
    
    fprintf('Iteration %d: loss=%.2f, Stationary: %d\n', iter, best_global_loss, stationary);
end

fprintf('Converged after %d iterations\n', iter);
fprintf('Global reference permutation: [%s]\n', num2str(best_global_perm));
end
