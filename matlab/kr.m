function P = kr(varargin)
% KR  Khatri-Rao (column-wise Kronecker) product, used by khatrirao_fast.m.
%   kr(A1, A2, ..., An) or kr({A1, ..., An}) returns
%   [kron(kron(A1(:,r), A2(:,r)), ...)] for each column r, the same as
%   Tensor Toolbox khatrirao(A1, ..., An). Added because kr is not in
%   Tensor Toolbox v3.8.
if nargin == 1 && iscell(varargin{1}), A = varargin{1}; else, A = varargin; end
R = size(A{1}, 2);
P = A{1};
for i = 2:numel(A)
    B = A{i};
    P = reshape(reshape(B, [size(B, 1), 1, R]) .* reshape(P, [1, size(P, 1), R]), [], R);
end
end
