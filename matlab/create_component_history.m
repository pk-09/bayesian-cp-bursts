function Hist = create_component_history(Factors_history, burnin, end_iter)
% Copied unchanged from decision_theoretic_based_aligner.m so it can be called from the batch driver.
% Factors_history: {N_total_samples x N_modes cell array}
% burnin: discard first burnin samples
% end_iter: use only up to end_iter (convergence point)
% Hist: {N_samples x R cell array}

if nargin < 2
    burnin = 0;
end
if nargin < 3
    end_iter = size(Factors_history, 1);  % Default: use all
end

total_rows = size(Factors_history, 1);
N_modes = size(Factors_history, 2);

% Effective range: after burnin, up to end_iter
N_samples = end_iter - burnin + 1;
if N_samples <= 0
    error('No samples in range [burnin+1=%d, end_iter=%d]', burnin+1, end_iter);
end

if end_iter > total_rows
    warning('end_iter=%d > total_rows=%d: using max available', end_iter, total_rows);
    end_iter = total_rows;
    N_samples = end_iter - burnin;
end

% Get R from first valid sample
first_valid = burnin + 1;
R = size(Factors_history{first_valid, 1}, 2);
fprintf('Creating Hist: samples %d:%d (%d total) x %d components\n', ...
    burnin+1, end_iter, N_samples, R);

Hist = cell(N_samples, R);

for s = 1:N_samples
    sample_idx = s + burnin - 1;
    
    for r = 1:R
        concat_vec = [];
        for n = 1:N_modes
            A_n = Factors_history{sample_idx, n};
            
            if size(A_n, 2) < r
                warning('Dim mismatch at s=%d,r=%d,n=%d: skipping', s, r, n);
                concat_vec = [];
                break;
            end
            
            concat_vec = [concat_vec; A_n(:, r)];
        end
        Hist{s, r} = concat_vec;
    end
end

fprintf('SUCCESS: Each Hist{s,r} has length %d\n', length(Hist{1,1}));
end
