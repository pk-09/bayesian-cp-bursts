function r = gamrnd(a, b)
% GAMRND  Fallback for the Statistics Toolbox function (loaded only when it is
% missing). Gamma random numbers with shape a and SCALE b, same as gamrnd(a, b).
% Uses MATLAB's base randg when available, otherwise Marsaglia & Tsang (2000).
if isscalar(a) && ~isscalar(b), a = a * ones(size(b)); end
if isscalar(b) && ~isscalar(a), b = b * ones(size(a)); end
if exist('randg', 'builtin') || exist('randg', 'file')
    r = b .* randg(a);
else
    r = zeros(size(a));
    for i = 1:numel(a)
        r(i) = b(i) * gamma_mt(a(i));
    end
end
end

function x = gamma_mt(a)
% Marsaglia & Tsang (2000) for unit-scale Gamma(a); boost for a < 1.
if a < 1
    x = gamma_mt(a + 1) * rand^(1 / a);
    return
end
d = a - 1/3;
c = 1 / sqrt(9 * d);
while true
    z = randn;
    v = (1 + c * z)^3;
    if v <= 0, continue; end
    u = rand;
    if log(u) < 0.5 * z^2 + d - d * v + d * log(v)
        x = d * v;
        return
    end
end
end
