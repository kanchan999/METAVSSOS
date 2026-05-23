"""
Benchmark problem definitions for the SDP-vs-Metaheuristic comparison.

Each problem is a subclass of pymoo's ElementwiseProblem. The numeric
definitions here MUST match the YALMIP/sdpvar definitions in
matlab/problems/p*.m exactly.
"""

from __future__ import annotations

import numpy as np
from pymoo.core.problem import ElementwiseProblem


# ---------------------------------------------------------------------------
# Problem 1: 3-objective convex (Lee, Sisarat, Jiao 2021).
# ---------------------------------------------------------------------------
class P1(ElementwiseProblem):
    name = "P1"
    n_var = 2
    n_obj = 3
    n_constr = 2
    xl = np.array([0.0, 0.0])
    xu = np.array([5.0, 5.0])

    def __init__(self):
        super().__init__(n_var=self.n_var, n_obj=self.n_obj,
                         n_constr=self.n_constr, xl=self.xl, xu=self.xu)

    def _evaluate(self, x, out, *args, **kwargs):
        x1, x2 = x[0], x[1]
        f1 = (x1 - 3) ** 2 + (x2 - 2) ** 2
        f2 = x1 + x2
        f3 = x1 + 2 * x2
        out["F"] = [f1, f2, f3]
        # pymoo uses the convention g(x) <= 0 for feasibility.
        # The native problem definition uses g_i(x) >= 0, so we negate.
        out["G"] = [-x1, -x2]


# ---------------------------------------------------------------------------
# Problem 2: 2-objective non-convex (Magron, Henrion, Lasserre 2014).
# ---------------------------------------------------------------------------
class P2(ElementwiseProblem):
    name = "P2"
    n_var = 2
    n_obj = 2
    n_constr = 2
    xl = np.array([-1.5, -0.2])
    xu = np.array([ 1.5,  2.6])

    def __init__(self):
        super().__init__(n_var=self.n_var, n_obj=self.n_obj,
                         n_constr=self.n_constr, xl=self.xl, xu=self.xu)

    def _evaluate(self, x, out, *args, **kwargs):
        x1, x2 = x[0], x[1]
        out["F"] = [-x1, x1 + x2 ** 2]
        out["G"] = [-( -x1 ** 2 + x2),
                    -(-x1 - 2 * x2 + 3)]


# ---------------------------------------------------------------------------
# Problem 3: 2-objective non-convex with cubic constraint.
# ---------------------------------------------------------------------------
class P3(ElementwiseProblem):
    name = "P3"
    n_var = 2
    n_obj = 2
    n_constr = 2
    xl = np.array([0.0, 0.0])
    xu = np.array([5.0, 5.0])

    def __init__(self):
        super().__init__(n_var=self.n_var, n_obj=self.n_obj,
                         n_constr=self.n_constr, xl=self.xl, xu=self.xu)

    def _evaluate(self, x, out, *args, **kwargs):
        x1, x2 = x[0], x[1]
        f1 = ((x1 + x2 - 7.5) ** 2) / 4 + (x2 - x1 + 3) ** 2
        f2 = 0.4 * (x1 - 1) ** 2 + 0.4 * (x2 - 4) ** 2
        out["F"] = [f1, f2]
        g1 = -((x1 - 2) ** 3) / 2 - x2 + 2.5
        g2 = -x1 - x2 + 8 * (x2 - x1 + 0.65) ** 2 + 3.85
        out["G"] = [-g1, -g2]


# ---------------------------------------------------------------------------
# Problem 4: 2-objective convex (adapted from Lee, Sisarat, Jiao 2021).
# ---------------------------------------------------------------------------
class P4(ElementwiseProblem):
    name = "P4"
    n_var = 2
    n_obj = 2
    n_constr = 2
    xl = np.array([-1.0, -1.0])
    xu = np.array([ 3.0,  3.0])

    def __init__(self):
        super().__init__(n_var=self.n_var, n_obj=self.n_obj,
                         n_constr=self.n_constr, xl=self.xl, xu=self.xu)

    def _evaluate(self, x, out, *args, **kwargs):
        x1, x2 = x[0], x[1]
        f1 = (x1 - 1) ** 2 + x2 ** 2
        f2 = x1 ** 2 + (x2 - 1) ** 2
        out["F"] = [f1, f2]
        out["G"] = [-(x1 + x2 - 0.5),
                    -(-x1 - x2 + 3.0)]


# ---------------------------------------------------------------------------
# Problem 5: 2-objective non-convex with disconnected feasible region.
# ---------------------------------------------------------------------------
class P5(ElementwiseProblem):
    name = "P5"
    n_var = 2
    n_obj = 2
    n_constr = 2
    xl = np.array([ 0.0, -2.0])
    xu = np.array([ 3.0,  2.0])

    def __init__(self):
        super().__init__(n_var=self.n_var, n_obj=self.n_obj,
                         n_constr=self.n_constr, xl=self.xl, xu=self.xu)

    def _evaluate(self, x, out, *args, **kwargs):
        x1, x2 = x[0], x[1]
        f1 = x1 ** 2 + x2 ** 2
        f2 = (x1 - 3) ** 2 + x2 ** 2
        out["F"] = [f1, f2]
        g1 = -x1 * (x1 - 1) * (x1 - 2) * (x1 - 3)
        g2 = 4 - x2 ** 2
        out["G"] = [-g1, -g2]


# ---------------------------------------------------------------------------
# Problem 6: 3-variable, 3-objective convex (adapted from Miettinen 1999).
# ---------------------------------------------------------------------------
class P6(ElementwiseProblem):
    name = "P6"
    n_var = 3
    n_obj = 3
    n_constr = 1
    xl = np.array([0.0, 0.0, 0.0])
    xu = np.array([2.0, 2.0, 2.0])

    def __init__(self):
        super().__init__(n_var=self.n_var, n_obj=self.n_obj,
                         n_constr=self.n_constr, xl=self.xl, xu=self.xu)

    def _evaluate(self, x, out, *args, **kwargs):
        x1, x2, x3 = x[0], x[1], x[2]
        f1 = (x1 - 1) ** 2 + x2 ** 2 + x3 ** 2
        f2 = x1 ** 2 + (x2 - 1) ** 2 + x3 ** 2
        f3 = x1 ** 2 + x2 ** 2 + (x3 - 1) ** 2
        out["F"] = [f1, f2, f3]
        out["G"] = [-(-x1 - x2 - x3 + 2)]


# ---------------------------------------------------------------------------
# Problem 7: 2-objective non-convex degree-4 (adapted from Henrion 2009).
# ---------------------------------------------------------------------------
class P7(ElementwiseProblem):
    name = "P7"
    n_var = 2
    n_obj = 2
    n_constr = 2
    xl = np.array([-1.5, -1.5])
    xu = np.array([ 1.5,  1.5])

    def __init__(self):
        super().__init__(n_var=self.n_var, n_obj=self.n_obj,
                         n_constr=self.n_constr, xl=self.xl, xu=self.xu)

    def _evaluate(self, x, out, *args, **kwargs):
        x1, x2 = x[0], x[1]
        f1 = (x1 - 1) ** 2 + x2 ** 4
        f2 = x1 ** 4 + (x2 - 1) ** 2
        out["F"] = [f1, f2]
        out["G"] = [-(2 - x1 ** 2 - x2 ** 2),
                    -(x1 + x2 + 1)]


# ---------------------------------------------------------------------------
# Problem 8: Sparse polynomial regression model selection
# (real-world application; degree-2 polynomial; n = 5).
#
# Fits a linear regressor on the sklearn diabetes dataset's top-5
# features (selected by absolute marginal correlation with the
# standardized target). f1 is mean squared error (quadratic in w),
# f2 is the L2 complexity penalty.
# ---------------------------------------------------------------------------
class P8(ElementwiseProblem):
    name = "P8"
    n_var = 5
    n_obj = 2
    n_constr = 1               # only the ball constraint; box bounds via xl/xu
    xl = -1.0 * np.ones(5)
    xu =  1.0 * np.ones(5)

    # Precomputed constants from sklearn.datasets.load_diabetes()
    # (m = 442, p = 10 originals; standardized, top-5 by |corr| with y).
    # Selected features (in order): bmi, s5, bp, s4, s3.
    Q = np.array([
        [ 1.00000000,  0.44615654,  0.39541090,  0.41380660, -0.36681098],
        [ 0.44615654,  1.00000000,  0.39348011,  0.61785897, -0.39857729],
        [ 0.39541090,  0.39348011,  1.00000000,  0.25765005, -0.17876163],
        [ 0.41380660,  0.61785897,  0.25765005,  1.00000000, -0.73849273],
        [-0.36681098, -0.39857729, -0.17876163, -0.73849273,  1.00000000]
    ])
    q = np.array([+0.58645013, +0.56588259, +0.44148176,
                  +0.43045288, -0.39478925])
    c = 1.00000000
    rho = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

    def __init__(self):
        super().__init__(n_var=self.n_var, n_obj=self.n_obj,
                         n_constr=self.n_constr, xl=self.xl, xu=self.xu)

    def _evaluate(self, w, out, *args, **kwargs):
        w = np.asarray(w, dtype=float)
        f1 = float(w @ self.Q @ w - 2.0 * (self.q @ w) + self.c)
        f2 = float(w @ (self.rho * w))
        out["F"] = [f1, f2]
        # Inequality: w'w <= 2  =>  pymoo convention G(x) <= 0  =>  G = w'w - 2
        out["G"] = [float(w @ w - 2.0)]


# ---------------------------------------------------------------------------
# Registry for easy iteration.
# ---------------------------------------------------------------------------
ALL_PROBLEMS = [P1, P2, P3, P4, P5, P6, P7, P8]


def get_problem(name: str) -> ElementwiseProblem:
    """Return an instantiated problem object by name (case-insensitive)."""
    name = name.upper()
    for cls in ALL_PROBLEMS:
        if cls.name == name:
            return cls()
    raise KeyError(f"Unknown problem: {name}")
