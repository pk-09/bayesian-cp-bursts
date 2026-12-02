% Modified for "Bayesian CP Tensor Decomposition Framework for Resting-State M/EEG Burst Analysis" (2026):
% stores the burn-in and FWSR stopping iterations (burnin_used, final_iter_used). Original: Zecan Yang,
% https://github.com/zecanyang/BNTC (MIT licence, see THIRD_PARTY.md).
classdef BayesianNNCP_Gibbs
    properties
        yTensor;  orgTensor, Map, NoiseT;
        rank;  ARD; num_observation; DIMRED;
        alpha_tau_0;  beta_tau_0;
        alpha_lambda_0; beta_lambda_0;
        dim; order;
        Factors; lambadk; tau; KrFast; nMap;
        XHat; RMSE_List; tau_history;
        Factors_history; lambda_history; alpha_lambda_history;
        beta_lambda_history; munr_history; tnr_history;
        burnin_used; final_iter_used;   % added: window used by burn_out (for relabeling)
    end

    methods
        % Constructor
        function obj = BayesianNNCP_Gibbs(yTensor, Map, rank, ARD, hyperparameters)
            obj.yTensor = yTensor;
            obj.Map = Map;
            obj.rank = rank;
            obj.ARD = ARD;
            obj.alpha_tau_0 = hyperparameters.alpha_tau_0;
            obj.beta_tau_0 = hyperparameters.beta_tau_0;
            obj.alpha_lambda_0 = hyperparameters.alpha_lambda_0;
            obj.beta_lambda_0 = hyperparameters.beta_lambda_0;
            obj.orgTensor = hyperparameters.orgTensor;
            obj.NoiseT = hyperparameters.NoiseT;
            obj.DIMRED = hyperparameters.DIMRED;
        end

        % Initialize parameters
        function self = initialize(self)
            self.dim = size(self.yTensor);
            self.order = ndims(self.yTensor);
            self.Factors = cell(self.order, 1);
            for n = 1:self.order
                self.Factors{n} = zeros(self.dim(n), self.rank);
            end
            self.lambadk = zeros(self.rank, 1);
            self.num_observation = sum(self.Map(:));
            for k = 1:self.rank
                self.lambadk(k) = self.alpha_lambda_0 / self.beta_lambda_0;
            end
            for n = 1:self.order
                for i = 1:self.dim(n)
                    self.Factors{n}(i,:) = Probability_draw.exponential_draw(self.lambadk)';
                end
            end
            self.tau = Probability_draw.gamma_darw(self.alpha_tau(), self.beta_tau());
            initRMSE = lyRMSE(self.orgTensor, double(ktensor(self.Factors)));

            fprintf('Initialise Factors Tensor RMSE: %g\n', initRMSE);
        end

        % Run Gibbs sampler with Geweke convergence check
        function self = run(self, RUN_MAX_iterations, AVG_MAX_iterations)
            self.Factors_history = cell(RUN_MAX_iterations, self.order);
            self.lambda_history = cell(RUN_MAX_iterations, 1);
            self.tau_history = zeros(RUN_MAX_iterations, 1);
            self.RMSE_List = zeros(RUN_MAX_iterations+1, 1);
            self.alpha_lambda_history = zeros(RUN_MAX_iterations, 1);
            self.beta_lambda_history = cell(RUN_MAX_iterations, 1);
            self.munr_history = cell(RUN_MAX_iterations, self.order);
            self.tnr_history  = cell(RUN_MAX_iterations, self.order);

            burnin = 100;
            burnin_found = false;
            final_iter = RUN_MAX_iterations;
            epsilon_lambda = 0.1;
            epsilon_tau = 0.2;
            alpha = 0.05;
            final_iter = RUN_MAX_iterations;

            for iter = 1:RUN_MAX_iterations

                for k = 1:self.rank
                    self.lambadk(k) = Probability_draw.gamma_darw(self.alpha_lambda(), self.beta_lambda(k));
                end

                for n = 1:self.order
                    self = updateCoParameter(self, n);

                    % Draw all columns first
                    for r = 1:self.rank
                        tau_Factor_n_r = self.tau_Factor(r);
                        mu_Factor_n_r  = self.mu_Factor(tau_Factor_n_r, n, r);
                        self.Factors{n}(:,r) = Probability_draw.TN_vector_draw(mu_Factor_n_r, tau_Factor_n_r);
                    end

                    % Store history (after thresholding)
                    mu_cells = cell(self.rank,1);
                    tau_cells = cell(self.rank,1);
                    for r = 1:self.rank
                        tau_Factor_n_r = self.tau_Factor(r);
                        mu_Factor_n_r  = self.mu_Factor(tau_Factor_n_r, n, r);
                        mu_cells{r} = mu_Factor_n_r;
                        tau_cells{r} = tau_Factor_n_r;
                    end
                    self.munr_history{iter, n} = mu_cells;
                    self.tnr_history{iter, n} = tau_cells;
                end

                self.tau = Probability_draw.gamma_darw(self.alpha_tau(), self.beta_tau());

                % ============================================
                % AUTOMATIC PRUNING (paper-faithful ARD rule)
                % Diagnostic prints:
                %   prune_tol   = threshold used this iteration
                %   pruned_flag = 1 if rank reduced, 0 otherwise
                % ============================================
                if self.ARD && self.DIMRED == true && iter >= 2
                    pruned_flag = 0;   % default: no pruning this iteration

                    % Stack factor matrices vertically like paper: A = [A^(1); A^(2); ...]
                    Zall = cell2mat(self.Factors);           % (sum_n I_n) x R

                    % Per-component importance: delta_r = diag(A' * A)
                    comPower = diag(Zall' * Zall);           % R x 1, nonnegative

                    % Paper-style pruning threshold
                    % hyperparameter eta is set to 1e-4 in the paper experiments
                    eta = 1e-4;
                    Afrob = norm(Zall, 'fro');
                    if Afrob <= 0
                        Afrob = eps;
                    end

                    denom = prod(self.dim) * Afrob;
                    if denom <= 0
                        denom = eps;
                    end

                    thr = eta / denom;

                    % Keep components whose importance exceeds threshold
                    keep_idx = (comPower >= thr);

                    % Safety: never prune everything
                    if ~any(keep_idx)
                        [~, maxk] = max(comPower);
                        keep_idx(maxk) = true;
                    end

                    old_rank = self.rank;
                    new_rank = sum(keep_idx);

                    % Prune only if rank actually decreases
                    if new_rank < old_rank
                        pruned_flag = 1;

                        % Prune lambdas
                        self.lambadk = self.lambadk(keep_idx);

                        % Prune factors
                        for n = 1:self.order
                            self.Factors{n} = self.Factors{n}(:, keep_idx);
                        end

                        % Update rank
                        self.rank = new_rank;

                        % Trim old lambda history so future diagnostics stay aligned
                        for t = 1:length(self.lambda_history)
                            if ~isempty(self.lambda_history{t})
                                lv = self.lambda_history{t};
                                if length(lv) == old_rank
                                    self.lambda_history{t} = lv(keep_idx);
                                end
                            end
                        end

                        % Trim stored factor history if already populated
                        for t = 1:size(self.Factors_history, 1)
                            for n = 1:self.order
                                if ~isempty(self.Factors_history{t, n})
                                    Ftmp = self.Factors_history{t, n};
                                    if size(Ftmp, 2) == old_rank
                                        self.Factors_history{t, n} = Ftmp(:, keep_idx);
                                    end
                                end
                            end
                        end
                    end

                    % ---- diagnostics you can monitor live ----
                    fprintf(['PruneDiag | iter=%4d | tol=% .6e | pruned=%d | ' ...
                             'rank_before=%d | rank_after=%d | minPow=% .6e | maxPow=% .6e\n'], ...
                             iter, thr, pruned_flag, old_rank, self.rank, min(comPower), max(comPower));
                end
                % ============================================
                % END OF PRUNING CODE
                % ============================================


                self.XHat = double(ktensor(self.Factors));
                self.RMSE_List(iter) = lyRMSE(self.orgTensor, double(self.XHat));

                for n = 1:self.order
                    self.Factors_history{iter, n} = self.Factors{n};
                end
                self.lambda_history{iter} = self.lambadk(:);
                self.tau_history(iter) = self.tau;

                % Store current alpha_lambda (same for all r)
                current_alpha_lambda = self.alpha_lambda();
                self.alpha_lambda_history(iter) = current_alpha_lambda;

                % Store beta_lambda vector for current iteration in cell
                self.beta_lambda_history{iter} = zeros(self.rank, 1);
                for k = 1:self.rank
                    self.beta_lambda_history{iter}(k) = self.beta_lambda(k);
                end

                if mod(iter, 2) == 0 && iter > burnin + 10 && ~burnin_found
                    % Use only post-burnin samples
                    start_idx = burnin + 1;
                    n_post = iter - burnin;

                    % Get current rank from lambda_history
                    lambda_now = self.lambda_history{start_idx};
                    current_rank = length(lambda_now);

                    % ---------- Per-lambda_r chains ----------
                    Z_lambda = zeros(current_rank, 1);
                    for r = 1:current_rank
                        lambda_r_chain = zeros(n_post, 1);
                        for t = start_idx:iter
                            if length(self.lambda_history{t}) >= r
                                lambda_r_chain(t - burnin) = self.lambda_history{t}(r);
                            else
                                lambda_r_chain(t - burnin) = 0;
                            end
                        end
                        if std(lambda_r_chain) > 1e-12
                            res_r = self.geweke_diag(lambda_r_chain, 0.1, 0.5);
                            Z_lambda(r) = res_r.z;
                        else
                            Z_lambda(r) = 0;
                        end
                    end

                    % ---------- Global tau chain (scalar) ----------
                    tau_chain = zeros(n_post, 1);
                    for t = start_idx:iter
                        tau_chain(t - burnin) = self.tau_history(t);
                    end
                    res_tau = self.geweke_diag(tau_chain, 0.1, 0.5);
                    Z_tau = res_tau.z;

                    % Print results
                    fprintf('Geweke Z-scores:\n');
                    fprintf('Lambda_r (per component): ');
                    disp(Z_lambda');
                    fprintf('Tau (global): %g\n', Z_tau);

                    % Convergence decision
                    thresh = 3;
                    conv_lambda = all(abs(Z_lambda) < thresh);
                    conv_tau = abs(Z_tau) < thresh;

                    if conv_lambda && conv_tau && ~burnin_found
                        burnin = iter;
                        burnin_found = true;
                        disp(['Burn-in detected at iteration ', num2str(burnin)]);
                    end
                end

                if mod(iter, 2) == 0 && burnin_found && iter > burnin + 10
                    alpha = 0.05;

                    start_idx = burnin + 1;
                    n_post = iter - burnin;

                    lambda_converged = true;
                    tau_converged    = true;

                    % Get current rank
                    lambda_now = self.lambda_history{start_idx};
                    current_rank = length(lambda_now);

                    % ----- FWSR for each lambda_r -----
                    hw_lambda = zeros(current_rank, 1);
                    for r = 1:current_rank
                        lambda_r_chain = zeros(n_post, 1);
                        for t = start_idx:iter
                            if length(self.lambda_history{t}) >= r
                                lambda_r_chain(t - burnin) = self.lambda_history{t}(r);
                            else
                                lambda_r_chain(t - burnin) = 0;
                            end
                        end

                        if std(lambda_r_chain) > 1e-12
                            [stop_r, ~, hw_r] = self.checkFWSR(lambda_r_chain, epsilon_lambda, alpha);
                            hw_lambda(r) = hw_r;
                            if ~stop_r
                                lambda_converged = false;
                            end
                        else
                            hw_lambda(r) = 0;
                        end
                    end

                    % ----- FWSR for Global Tau -----
                    tau_chain = zeros(n_post, 1);
                    for t = start_idx:iter
                        tau_chain(t - burnin) = self.tau_history(t);
                    end
                    [stop_tau, ~, hw_tau] = self.checkFWSR(tau_chain, epsilon_tau, alpha);

                    % Print results
                    fprintf('FWSR half-widths:\n');
                    fprintf('Lambda_r: ');
                    disp(hw_lambda');
                    fprintf('Tau (global): %g\n', hw_tau);

                    if ~stop_tau
                        tau_converged = false;
                    end

                    if lambda_converged && tau_converged
                        final_iter = iter;
                        disp(['FWSR convergence for all lambda_r and tau at iteration ', num2str(final_iter)]);
                        break;
                    end
                end

                fprintf('Iter %3d.  RMSE:%g \n', iter, self.RMSE_List(iter));
            end

            self.burnin_used = burnin;          % added
            self.final_iter_used = final_iter;  % added
            self = self.burn_out(burnin, final_iter);
            self.RMSE_List(final_iter+1) = lyRMSE(self.orgTensor, double(self.XHat));
        end

        % burn_out: average only post-burnin samples up to last used iteration
        function self = burn_out(self, burnin, final_iter)
            fprintf('AVG—values: burn-out over post-burnin samples...\n');
            num_avg_iters = final_iter - burnin;
            Factors_List = cell(self.order, 1);
            XHat_SUM = zeros(self.dim);

            for n = 1:self.order
                Factors_List{n} = zeros(self.dim(n), self.rank);
            end

            for t = (burnin+1):final_iter
                for n = 1:self.order
                    Factors_List{n} = Factors_List{n} + self.Factors_history{t, n};
                end

                for n = 1:self.order
                    self.Factors{n} = self.Factors_history{t, n};
                end
                xhat = double(ktensor(self.Factors));
                XHat_SUM = XHat_SUM + xhat;
            end

            for n = 1:self.order
                self.Factors{n} = Factors_List{n}/num_avg_iters;
            end
            self.XHat = XHat_SUM/num_avg_iters;
            fprintf('Gibbs_burn_out end.....: AVG_XHat_RMSE:%g \n', lyRMSE(self.orgTensor, self.XHat));
        end

        % tau_a
        function tau_a = alpha_tau(self)
            tau_a = self.alpha_tau_0 + self.num_observation./2;
        end

        % tau_b
        function tau_b = beta_tau(self)
            temp = 0.5*(self.Map .* (self.yTensor-double(ktensor(self.Factors))).^2);
            tau_b = self.beta_tau_0 + sum(temp(:));
        end

        % lambda_a
        function lambda_a = alpha_lambda(self)
            lambda_a = self.alpha_lambda_0 + sum(self.dim(:));
        end

        % lambda_b
        function lambda_b = beta_lambda(self,k)
            tmp = 0;
            for n = 1:self.order
                tmp = tmp + sum(self.Factors{n}(:,k));
            end
            lambda_b = self.beta_lambda_0 + tmp;
        end

        % Factor Matrix tau index by n
        function res = tau_Factor(self, r)
            tmp1 = self.nMap .* self.KrFast(:,r).^2';
            tmp2 = self.tau .* tmp1;
            res = sum(tmp2, 2);
        end

        function res = mu_Factor(self, tau_Facotr, n, r)
            tmp1 = self.yTensor - double(ktensor(self.Factors)) + ktensor_r(self.Factors, r);
            tmp2 = double(tenmat(tmp1, n)) .* self.KrFast(:, r)';
            tmp3 = self.nMap .* tmp2;
            tmp4 = sum(tmp3, 2);
            res = 1./(tau_Facotr) .* (-self.lambadk(r) + self.tau .* tmp4);
        end

        function self = updateCoParameter(self, n)
            self.KrFast = khatrirao_fast(self.Factors{[1:n-1, n+1:self.order]}, 'r');
            self.nMap = double(tenmat(self.Map, n));
        end
    end

    methods (Access = private)
        function [stop_flag, n_samples, half_width] = checkFWSR(self, chain_samples, epsilon, alpha)
            n = length(chain_samples);
            S_hat = self.spectral_density_0(chain_samples);
            sigma_hat = sqrt(S_hat / n);
            t_val = tinv(1 - alpha/2, n - 1);
            half_width = t_val * sigma_hat;
            stop_flag = (half_width < epsilon);
            n_samples = n;
        end

        function out = geweke_diag(self, x, frac1, frac2)
            if nargin < 2
                frac1 = 0.1;
            end
            if nargin < 3
                frac2 = 0.5;
            end
            if ~isscalar(frac1) || frac1 < 0 || frac1 > 1
                error('frac1 invalid');
            end
            if ~isscalar(frac2) || frac2 < 0 || frac2 > 1
                error('frac2 invalid');
            end
            if frac1 + frac2 > 1
                error('start and end sequences are overlapping');
            end
            n = length(x);
            start_idx1 = 1;
            end_idx1 = floor(frac1 * n);
            start_idx2 = ceil((1 - frac2) * n) + 1;
            end_idx2 = n;
            y1 = double(x(start_idx1:end_idx1));
            y2 = double(x(start_idx2:end_idx2));
            mean1 = mean(y1);
            mean2 = mean(y2);
            var1 = self.spectral_density_0(y1);
            var2 = self.spectral_density_0(y2);
            var1 = var1 / length(y1);
            var2 = var2 / length(y2);
            z = (mean1 - mean2) / sqrt(var1 + var2);
            out.z = z;
            out.frac = [frac1, frac2];
        end

        function S0 = spectral_density_0(self, x)
            x = x(:);
            n = length(x);
            if n < 2
                S0 = 0;
                return;
            end
            gamma0 = var(x, 1);
            if gamma0 == 0 || isnan(gamma0)
                S0 = 0;
                return;
            end
            max_lag = floor(n^(1/3));
            gamma = zeros(max_lag,1);
            x_mean = mean(x);
            for lag = 1:max_lag
                if (n - lag) < 1
                    gamma(lag) = 0;
                else
                    gamma(lag) = (1/n) * sum((x(1:n-lag) - x_mean) .* (x(lag+1:n) - x_mean));
                    if isnan(gamma(lag))
                        gamma(lag) = 0;
                    end
                end
            end
            weights = 1 - ((1:max_lag) / (max_lag + 1));
            S0 = gamma0 + 2 * sum(weights .* gamma);
            if numel(S0) ~= 1 || isnan(S0) || S0 < 0
                S0 = max(gamma0, 0);
            end
        end
    end
end