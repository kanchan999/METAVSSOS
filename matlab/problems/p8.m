function prob = p8()
% P8: Bi-objective sparse polynomial regression with bias-complexity
% trade-off.
%
% Real-world application: model selection for a degree-1 polynomial
% (linear) regressor on the sklearn diabetes dataset. The five top
% features by absolute marginal correlation with the standardized
% target are (in order): bmi, s5, bp, s4, s3. All five turn out to be
% original (degree-1) features, so the resulting regressor is linear
% in the diabetes inputs; the objective f1, however, is quadratic in
% the regression weights w, which is what places this problem
% squarely inside our polynomial framework.
%
% Decision variable:  w in R^5
%
% Objectives:
%   f_1(w) = mean squared error
%          = w' Q w  -  2 q' w  +  c
%       (Q, q, c are precomputed from the diabetes data)
%   f_2(w) = w' diag(rho) w
%       (rho_i = 1 here -- with all five selected features being
%        original features, we use a uniform L2 complexity penalty)
%
% Constraints:
%   |w_i| <= 1     (box constraint, polynomial degree 1)
%   w'w  <= 2      (ball/trust-region, polynomial degree 2)
%
% All polynomial inequalities have degree <= 2. The Pareto front is
% the classical bi-objective ridge regression curve.

    w = sdpvar(5, 1);

    % Precomputed constants from sklearn diabetes dataset.
    % (5 features selected by absolute correlation with standardized
    % target; m = 442 samples; all features standardized to zero mean
    % and unit variance.)
    Q = [...
         1.00000000  0.44615654  0.39541090  0.41380660 -0.36681098; ...
         0.44615654  1.00000000  0.39348011  0.61785897 -0.39857729; ...
         0.39541090  0.39348011  1.00000000  0.25765005 -0.17876163; ...
         0.41380660  0.61785897  0.25765005  1.00000000 -0.73849273; ...
        -0.36681098 -0.39857729 -0.17876163 -0.73849273  1.00000000 ...
    ];
    q = [+0.58645013 +0.56588259 +0.44148176 +0.43045288 -0.39478925]';
    c = 1.00000000;
    rho = [1.0 1.0 1.0 1.0 1.0];

    f1 = w' * Q * w - 2 * (q' * w) + c;
    f2 = w' * diag(rho) * w;

    % Polynomial inequality constraints (g_j(w) >= 0).
    g = { 1 + w(1);  1 - w(1); ...
          1 + w(2);  1 - w(2); ...
          1 + w(3);  1 - w(3); ...
          1 + w(4);  1 - w(4); ...
          1 + w(5);  1 - w(5); ...
          2 - w' * w };

    prob.name = 'P8';
    prob.n    = 5;
    prob.k    = 2;
    prob.x    = w;
    prob.f    = { f1; f2 };
    prob.g    = g;
    prob.lb   = -1 * ones(5, 1);
    prob.ub   =  1 * ones(5, 1);
    prob.degree = 2;
end
