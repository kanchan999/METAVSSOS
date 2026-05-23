function prob = p3()
% P3: 2-variable, 2-objective, non-convex with cubic constraint.
% Authors' construction.

    x = sdpvar(2, 1);
    f = { ((x(1) + x(2) - 7.5)^2)/4 + (x(2) - x(1) + 3)^2; ...
          0.4 * (x(1) - 1)^2 + 0.4 * (x(2) - 4)^2 };
    g = { -((x(1) - 2)^3)/2 - x(2) + 2.5; ...
          -x(1) - x(2) + 8 * (x(2) - x(1) + 0.65)^2 + 3.85; ...
          x(1);               %  x1 >= 0   (box)
          x(2);               %  x2 >= 0
          5 - x(1); ...
          5 - x(2) };

    prob.name = 'P3';
    prob.n    = 2;
    prob.k    = 2;
    prob.x    = x;
    prob.f    = f;
    prob.g    = g;
    prob.lb   = [0; 0];
    prob.ub   = [5; 5];
    prob.degree = 3;         % cubic constraint
end
