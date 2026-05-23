function prob = p5()
% P5: 2-variable, 2-objective, non-convex with DISCONNECTED feasible region.
% Adapted from Magron, Henrion, Lasserre (2014).
%
% The quartic  -x1 (x1-1)(x1-2)(x1-3) >= 0  forces
% x1 in [0,1] union [2,3].  Both components contribute to the
% Pareto front, producing a disconnected front.

    x = sdpvar(2, 1);
    f = { x(1)^2 + x(2)^2; ...
          (x(1) - 3)^2 + x(2)^2 };
    g = { -x(1) * (x(1) - 1) * (x(1) - 2) * (x(1) - 3); ...
          4 - x(2)^2; ...
          x(1);                       % x1 >= 0
          3 - x(1);                   % x1 <= 3
          x(2) + 2;                   % x2 >= -2
          2 - x(2) };                 % x2 <= 2

    prob.name = 'P5';
    prob.n    = 2;
    prob.k    = 2;
    prob.x    = x;
    prob.f    = f;
    prob.g    = g;
    prob.lb   = [ 0; -2];
    prob.ub   = [ 3;  2];
    prob.degree = 4;
end
