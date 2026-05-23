function front = wcsm(prob, opts)
% WCSM  Weighted Convex Sum Method for multi-objective polynomial optimization.
%
%   front = WCSM(prob, opts) returns an (M x k) matrix whose rows are the
%   objective vectors obtained for each weight vector. Decision variables
%   are sought via SDP relaxation of the scalarized polynomial subproblem
%   weighted-sum problem
%       min_x  sum_i  lambda_i * f_i(x)   s.t.  g_j(x) >= 0.
%
%   prob  - struct from problems/p<i>.m
%   opts  - struct with optional fields
%             .step           weight-vector grid step (default 0.02)
%             .relax_order    moment-SOS relaxation order (default
%                             max(prob.degree, 2))
%             .verbose        true/false (default false)
%
%   The function also writes the front to results/wcsm_<name>.csv.

    if nargin < 2, opts = struct(); end
    if ~isfield(opts, 'step'),        opts.step = 0.02;            end
    if ~isfield(opts, 'relax_order'), opts.relax_order = ...
            max(ceil(prob.degree/2), 1);                            end
    if ~isfield(opts, 'verbose'),     opts.verbose = false;        end

    % --------------------------------------------------------------------
    % Generate uniform weight vectors on the (k-1) simplex.
    % --------------------------------------------------------------------
    weights = simplex_weights(prob.k, opts.step);
    M = size(weights, 1);
    if opts.verbose
        fprintf('WCSM on %s: %d weight vectors, relax order %d\n', ...
                prob.name, M, opts.relax_order);
    end

    % --------------------------------------------------------------------
    % Convert constraint cell array to a YALMIP constraint object.
    % --------------------------------------------------------------------
    Fcons = [];
    for j = 1:numel(prob.g)
        Fcons = [Fcons; prob.g{j} >= 0];
    end

    % --------------------------------------------------------------------
    % Sweep over weight vectors.
    % --------------------------------------------------------------------
    front = zeros(M, prob.k);
    valid = false(M, 1);
    sdp_opts = sdpsettings('solver', 'mosek', 'verbose', 0, ...
                           'cachesolvers', 1);

    for m = 1:M
        % Build the scalarized objective.
        h = 0;
        for i = 1:prob.k
            h = h + weights(m, i) * prob.f{i};
        end

        % Solve the moment relaxation.
        [sol, x_star] = solvemoment(Fcons, h, sdp_opts, opts.relax_order);

        if sol.problem == 0 && ~isempty(x_star)
            x_val = double(x_star{1});       % primal solution recovered
            % Evaluate each objective at the recovered point.
            for i = 1:prob.k
                front(m, i) = double(replace(prob.f{i}, prob.x, x_val));
            end
            valid(m) = true;
        elseif sol.problem == 0
            % Solved but no primal recovery; use relaxed objective values.
            for i = 1:prob.k
                front(m, i) = relaxdouble(prob.f{i});
            end
            valid(m) = true;
        else
            if opts.verbose
                fprintf('  weight %d/%d: solver problem %d (%s)\n', ...
                        m, M, sol.problem, yalmiperror(sol.problem));
            end
        end
    end

    front = front(valid, :);

    % Save the raw front to CSV for downstream Python analysis.
    save_front('wcsm', prob.name, front);
end
