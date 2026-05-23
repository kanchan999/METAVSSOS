function prob = p4()
% P4: 2-variable, 2-objective, convex.
% Adapted from Lee, Sisarat, Jiao (2021).
% Strictly convex quadratics on a polyhedral slab.

    x = sdpvar(2, 1);
    f = { (x(1) - 1)^2 + x(2)^2; ...
          x(1)^2 + (x(2) - 1)^2 };
    g = { x(1) + x(2) - 0.5; ...                  %  x1 + x2 >= 0.5
          -x(1) - x(2) + 3.0; ...                 %  x1 + x2 <= 3
          x(1) + 1;       %  -1 <= x1 (box)
          x(2) + 1;       %  -1 <= x2
          3 - x(1); ...
          3 - x(2) };

    prob.name = 'P4';
    prob.n    = 2;
    prob.k    = 2;
    prob.x    = x;
    prob.f    = f;
    prob.g    = g;
    prob.lb   = [-1; -1];
    prob.ub   = [ 3;  3];
    prob.degree = 2;
end
