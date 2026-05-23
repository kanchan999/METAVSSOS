function prob = p2()
% P2: 2-variable, 2-objective, non-convex.
% From Magron, Henrion, Lasserre (2014), Op. Res. Letters 42:432-437.

    x = sdpvar(2, 1);
    f = { -x(1); ...
          x(1) + x(2)^2 };
    g = { -x(1)^2 + x(2); ...            %  x2 >= x1^2
          -x(1) - 2*x(2) + 3 };          %  x1 + 2 x2 <= 3

    prob.name = 'P2';
    prob.n    = 2;
    prob.k    = 2;
    prob.x    = x;
    prob.f    = f;
    prob.g    = g;
    prob.lb   = [-1.5; -0.2];
    prob.ub   = [ 1.5;  2.6];
    prob.degree = 2;
end
