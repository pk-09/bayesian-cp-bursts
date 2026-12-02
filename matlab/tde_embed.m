function E = tde_embed(x, n_emb)
% TDE_EMBED  Time-delay embedding, identical to osl-dynamics time_embed
%            (osl_dynamics/data/processing.py) for a single channel.
%
%   E = tde_embed(x, n_emb) returns an n_emb x (N - n_emb + 1) matrix
%   (channels x time; osl returns the transpose, time x channels).
%   n_emb must be odd. Lags run from +k to -k samples, k = (n_emb-1)/2,
%   relative to the centre row: row 1 = x(t+k) ... row n_emb = x(t-k), so
%   row j is row 1 delayed by (j-1) samples, and k samples are lost at each
%   end. This is the layout of the existing control_XX_tde.mat files.
%
%   x      : source time series (vector, 256 Hz)
%   n_emb  : number of embeddings (15 here: lags -7..+7 = +/-27.3 ms at 256 Hz)

if mod(n_emb, 2) == 0
    error('n_embeddings must be an odd number (as in osl-dynamics).');
end
x = double(x(:)');
N = numel(x);
T = N - n_emb + 1;
if T < 1
    error('Signal shorter than the embedding window.');
end
E = zeros(n_emb, T);
for j = 1:n_emb
    E(j, :) = x((n_emb - j + 1):(n_emb - j + T));
end
end
