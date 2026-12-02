function r = exprnd(mu)
% EXPRND  Fallback for the Statistics Toolbox function (loaded only when it is
% missing). Exponential random numbers with MEAN mu, same as exprnd(mu).
r = -mu .* log(rand(size(mu)));
end
