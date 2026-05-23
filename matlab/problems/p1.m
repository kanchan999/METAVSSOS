function prob = p1()
% P1: 2-variable, 3-objective, convex.
% From Lee, Sisarat, Jiao (2021), J. Global Optim. 80:117-138.
%
% Returns a struct with the following fields:
%   prob.name      - 'P1'
%   prob.n         - number of decision variables
%   prob.k         - number of objectives
%   prob.x         - sdpvar vector of decision variables (length n)
%   prob.f         - cell array of k objective polynomials (sdpvars)
%   prob.g         - cell array of inequality constraints g_i(x) >= 0
%   prob.lb, prob.ub - lower/upper variable bounds (for metaheuristics)

    x = sdpvar(2, 1);
    f = { (x(1) - 3)^2 + (x(2) - 2)^2; ...
          x(1) + x(2); ...
          x(1) + 2 * x(2) };
    g = { x(1); ...          %  x1 >= 0
          x(2) };            %  x2 >= 0

    prob.name = 'P1';
    prob.n    = 2;
    prob.k    = 3;
    prob.x    = x;
    prob.f    = f;
    prob.g    = g;
    prob.lb   = [0;  0];
    prob.ub   = [5;  5];     % box restriction used for metaheuristic search
    prob.degree = 2;         % max degree of objectives/constraints
end
