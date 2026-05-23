function front = pssm(prob, opts)
% PSSM  Parametric Sublevel Set Method (Magron, Henrion, Lasserre 2014).
%
%   For bi-objective polynomial optimization
%       min  (f1(x), f2(x))   s.t.  g_j(x) >= 0
%   the Pareto curve can be traced by solving, for each scalar u,
%       v(u) = inf_x  f2(x)   s.t.  f1(x) <= u,  g_j(x) >= 0.
%   Sweeping u from u_min to u_max yields the lower envelope of the
%   Pareto front. Each sub-problem is itself a single-objective
%   polynomial optimization, which we solve via moment-SOS relaxation.
%
%   PSSM is restricted to BI-OBJECTIVE problems (k = 2). For tri-objective
%   problems we skip and return an empty front.
%
%   front = PSSM(prob, opts).

    if nargin < 2, opts = struct(); end
    if ~isfield(opts, 'n_samples'),   opts.n_samples = 100;       end
    if ~isfield(opts, 'relax_order'), ...
            opts.relax_order = max(ceil(prob.degree/2), 1) + 1; end
    if ~isfield(opts, 'verbose'),     opts.verbose = false;       end

    if prob.k ~= 2
        warning('PSSM:NotApplicable', ...
                'PSSM applies only to bi-objective problems; %s has k=%d. Skipping.', ...
                prob.name, prob.k);
        front = zeros(0, prob.k);
        save_front('pssm', prob.name, front);
        return
    end

    % --------------------------------------------------------------------
    % Step 1: find the range [u_min, u_max] of f1 over the feasible set.
    % --------------------------------------------------------------------
    Fcons = [];
    for j = 1:numel(prob.g)
        Fcons = [Fcons; prob.g{j} >= 0];
    end
    sdp_opts = sdpsettings('solver', 'mosek', 'verbose', 0, ...
                           'cachesolvers', 1);

    [sol_lo, x_lo] = solvemoment(Fcons,  prob.f{1}, sdp_opts, opts.relax_order);
    [sol_hi, x_hi] = solvemoment(Fcons, -prob.f{1}, sdp_opts, opts.relax_order);
    if sol_lo.problem ~= 0 || sol_hi.problem ~= 0
        warning('PSSM:NoRange', ...
                'Could not bracket f1 range for %s.', prob.name);
        front = zeros(0, 2);
        save_front('pssm', prob.name, front);
        return
    end
    u_min = relaxdouble(prob.f{1});                % from sol_lo
    % Re-solve for upper bound (sol_hi changed YALMIP state).
    [~, ~] = solvemoment(Fcons, -prob.f{1}, sdp_opts, opts.relax_order);
    u_max = -relaxdouble(-prob.f{1});

    if u_max <= u_min + 1e-9
        front = zeros(0, 2);
        save_front('pssm', prob.name, front);
        return
    end

    if opts.verbose
        fprintf('PSSM on %s: f1 range [%.4f, %.4f], %d samples\n', ...
                prob.name, u_min, u_max, opts.n_samples);
    end

    % --------------------------------------------------------------------
    % Step 2: sweep u and solve  min f2  s.t.  f1 <= u, g >= 0.
    % --------------------------------------------------------------------
    u_grid = linspace(u_min, u_max, opts.n_samples);
    front = zeros(opts.n_samples, 2);
    valid = false(opts.n_samples, 1);

    for k_idx = 1:opts.n_samples
        u = u_grid(k_idx);
        Fk = [Fcons; prob.f{1} <= u];
        [sol, x_star] = solvemoment(Fk, prob.f{2}, sdp_opts, opts.relax_order);
        if sol.problem == 0 && ~isempty(x_star)
            x_val = double(x_star{1});
            front(k_idx, 1) = double(replace(prob.f{1}, prob.x, x_val));
            front(k_idx, 2) = double(replace(prob.f{2}, prob.x, x_val));
            valid(k_idx) = true;
        elseif sol.problem == 0
            front(k_idx, 1) = u;                     % active constraint
            front(k_idx, 2) = relaxdouble(prob.f{2});
            valid(k_idx) = true;
        end
    end

    front = front(valid, :);
    save_front('pssm', prob.name, front);
end
