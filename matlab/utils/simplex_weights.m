function W = simplex_weights(k, step)
% SIMPLEX_WEIGHTS  Uniform weight-vector grid on the (k-1)-simplex.
%
%   W = SIMPLEX_WEIGHTS(k, step) returns an (M x k) matrix whose rows are
%   non-negative weight vectors summing to 1, with each component lying on
%   the multiples-of-step grid {0, step, 2*step, ..., 1}.
%
%   For k=2, M = round(1/step) + 1 (e.g. step=0.02 -> M=51).
%   For k=3, M = (round(1/step)+1)(round(1/step)+2)/2 (e.g. step=0.02 -> M=1326).

    if nargin < 2, step = 0.02; end
    N = round(1 / step);

    if k == 2
        a = (0:N)' / N;
        W = [a, 1 - a];
        return
    end

    if k == 3
        rows = cell(0, 1);
        for i = 0:N
            for j = 0:(N - i)
                r = (N - i - j);
                rows{end+1, 1} = [i, j, r] / N;
            end
        end
        W = cell2mat(rows);
        return
    end

    % General k: enumerate compositions of N into k parts.
    rows = enumerate_compositions(N, k);
    W = rows / N;
end

function out = enumerate_compositions(N, k)
% Enumerate all non-negative integer solutions of  sum_i a_i = N  with k parts.
    if k == 1
        out = N;
        return
    end
    out = zeros(0, k);
    for first = 0:N
        sub = enumerate_compositions(N - first, k - 1);
        out = [out; first * ones(size(sub, 1), 1), sub];
    end
end
