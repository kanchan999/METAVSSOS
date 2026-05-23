function prob = p6()
% P6: 3-variable, 3-objective, convex.
% Adapted from Miettinen (1999), Nonlinear Multiobjective Optimization.
% Three squared-distance objectives on a simplex-like region.

    x = sdpvar(3, 1);
    f = { (x(1) - 1)^2 + x(2)^2     + x(3)^2; ...
          x(1)^2     + (x(2) - 1)^2 + x(3)^2; ...
          x(1)^2     + x(2)^2       + (x(3) - 1)^2 };
    g = { -x(1) - x(2) - x(3) + 2; ...    % x1+x2+x3 <= 2
          x(1); ...                       % xi >= 0
          x(2); ...
          x(3) };

    prob.name = 'P6';
    prob.n    = 3;
    prob.k    = 3;
    prob.x    = x;
    prob.f    = f;
    prob.g    = g;
    prob.lb   = [0; 0; 0];
    prob.ub   = [2; 2; 2];
    prob.degree = 2;
end
