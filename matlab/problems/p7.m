function prob = p7()
% P7: 2-variable, 2-objective, non-convex, degree-4 objectives.
% Adapted from Henrion, Lasserre, Löfberg (2009),
% Optim. Methods Softw. 24:761-779 (GloptiPoly 3 benchmark suite).

    x = sdpvar(2, 1);
    f = { (x(1) - 1)^2 + x(2)^4; ...
          x(1)^4 + (x(2) - 1)^2 };
    g = { 2 - x(1)^2 - x(2)^2; ...        % disk of radius sqrt(2)
          x(1) + x(2) + 1; ...            % half-plane
          x(1) + 1.5; ...                 % box
          1.5 - x(1); ...
          x(2) + 1.5; ...
          1.5 - x(2) };

    prob.name = 'P7';
    prob.n    = 2;
    prob.k    = 2;
    prob.x    = x;
    prob.f    = f;
    prob.g    = g;
    prob.lb   = [-1.5; -1.5];
    prob.ub   = [ 1.5;  1.5];
    prob.degree = 4;
end
