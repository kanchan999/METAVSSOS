function front = moment_sos(prob, opts)
% MOMENT_SOS  Moment-SOS hierarchy for multi-objective polynomial optimization.
%
%   The moment-SOS hierarchy of Lasserre produces a sequence of SDP
%   relaxations whose optimal values converge to the true optimum of a
%   polynomial program. In the multi-objective setting we combine
%   moment-SOS relaxations with weighted scalarization:
%       min_x  sum_i lambda_i f_i(x)   s.t.  g_j(x) >= 0
%   solved at relaxation order d, where d is large enough that the
%   Lasserre hierarchy is essentially exact for the polynomial degrees
%   involved.
%
%   This differs from WCSM in two ways:
%     1. It uses a HIGHER relaxation order (d = max(deg/2, 2) + 1)
%        than WCSM's default, exploiting tighter SDP relaxations.
%     2. It attempts to extract global minimizers from the moment matrix
%        via rank/flat-extension certificates.
%
%   front = MOMENT_SOS(prob, opts).

    if nargin < 2, opts = struct(); end
    if ~isfield(opts, 'step'),        opts.step = 0.02;            end
    if ~isfield(opts, 'relax_order'), ...
            opts.relax_order = max(ceil(prob.degree/2), 1) + 1; end
    if ~isfield(opts, 'verbose'),     opts.verbose = false;        end

    weights = simplex_weights(prob.k, opts.step);
    M = size(weights, 1);
    if opts.verbose
        fprintf('Moment-SOS on %s: %d weight vectors, relax order %d\n',...
                prob.name, M, opts.relax_order);
    end

    Fcons = [];
    for j = 1:numel(prob.g)
        Fcons = [Fcons; prob.g{j} >= 0];
    end

    front = zeros(M, prob.k);
    valid = false(M, 1);
    sdp_opts = sdpsettings('solver', 'mosek', 'verbose', 0, ...
                           'cachesolvers', 1);

    for m = 1:M
        h = 0;
        for i = 1:prob.k
            h = h + weights(m, i) * prob.f{i};
        end

        [sol, x_star] = solvemoment(Fcons, h, sdp_opts, opts.relax_order);

        if sol.problem == 0 && ~isempty(x_star)
            x_val = double(x_star{1});
            for i = 1:prob.k
                front(m, i) = double(replace(prob.f{i}, prob.x, x_val));
            end
            valid(m) = true;
        elseif sol.problem == 0
            for i = 1:prob.k
                front(m, i) = relaxdouble(prob.f{i});
            end
            valid(m) = true;
        else
            if opts.verbose
                fprintf('  weight %d/%d: solver problem %d\n', ...
                        m, M, sol.problem);
            end
        end
    end

    front = front(valid, :);
    save_front('moment_sos', prob.name, front);
end
