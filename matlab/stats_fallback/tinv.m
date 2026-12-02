function t = tinv(p, v)
% TINV  Fallback for the Statistics Toolbox function (loaded only when it is
% missing). Inverse of Student's t CDF, using base MATLAB betaincinv:
% P(|T| > t) = I_{v/(v+t^2)}(v/2, 1/2).
if isscalar(p) && ~isscalar(v), p = p * ones(size(v)); end
if isscalar(v) && ~isscalar(p), v = v * ones(size(p)); end
q = 2 * min(p, 1 - p);
x = betaincinv(q, v / 2, 0.5);
t = sign(p - 0.5) .* sqrt(v .* (1 - x) ./ x);
t(p == 0.5) = 0;
end
