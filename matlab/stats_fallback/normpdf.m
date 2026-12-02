function y = normpdf(x, mu, sigma)
% NORMPDF  Fallback for the Statistics Toolbox function (loaded only when it is
% missing). Normal probability density, same as normpdf(x, mu, sigma).
if nargin < 2, mu = 0; end
if nargin < 3, sigma = 1; end
z = (x - mu) ./ sigma;
y = exp(-0.5 * z.^2) ./ (sqrt(2 * pi) .* sigma);
end
