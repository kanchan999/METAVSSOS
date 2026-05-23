"""
Run the three metaheuristic algorithms (NSGA-II, MODE via GDE3, MOEA/D) on
all seven benchmark problems with 30 independent trials each.

For each (algorithm, problem, trial) we save the Pareto front to
results/<algorithm>_<problem>_trial<seed>.csv. We also save a timings CSV
recording wall-clock seconds per trial.

Requires: pymoo >= 0.6, pymoode >= 0.2 (for GDE3).
    pip install pymoo pymoode

Notes
-----
pymoo's MOEA/D implementation does NOT support constraints directly.
We work around this by wrapping each constrained problem in
`PenalizedProblem`, which folds the inequality constraints into the
objectives via a death-penalty term, presenting MOEA/D with what looks
like an unconstrained problem. NSGA-II and MODE/GDE3 receive the
original constrained problem unchanged.
"""

from __future__ import annotations

import os
import time
import argparse
import numpy as np

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize

from problems import ALL_PROBLEMS

try:
    from pymoode.algorithms import GDE3
    HAVE_PYMOODE = True
except ImportError:
    HAVE_PYMOODE = False


# ---------------------------------------------------------------------------
# Penalty wrapper to make a constrained problem usable by MOEA/D.
# ---------------------------------------------------------------------------
class PenalizedProblem(ElementwiseProblem):
    """
    Wrap a constrained ElementwiseProblem so it presents itself as
    unconstrained, folding the constraint violation into every objective
    via a large penalty. Used for MOEA/D, which assert-rejects any
    problem with constraints.

    For each constraint g(x) <= 0 in the inner problem, the
    violation is max(g(x), 0). The total violation is summed across all
    constraints, multiplied by `penalty`, and added to every objective.
    This preserves dominance order on the feasible set while pushing
    infeasible solutions far up in objective space.
    """

    def __init__(self, inner, penalty: float = 1e6):
        # NOTE: do NOT pass n_constr; that's how MOEA/D refuses the problem.
        super().__init__(
            n_var=inner.n_var,
            n_obj=inner.n_obj,
            xl=inner.xl,
            xu=inner.xu,
        )
        self._inner = inner
        self._penalty = float(penalty)

    def _evaluate(self, x, out, *args, **kwargs):
        sub = {}
        self._inner._evaluate(x, sub)
        F = np.asarray(sub["F"], dtype=float)
        G = sub.get("G", None)
        if G is not None and len(G) > 0:
            viol = np.sum(np.maximum(np.asarray(G, dtype=float), 0.0))
        else:
            viol = 0.0
        out["F"] = F + self._penalty * viol


# ---------------------------------------------------------------------------
# Algorithm factories — given a problem instance, return a fresh algorithm.
# ---------------------------------------------------------------------------
def make_nsga2(problem):
    return NSGA2(
        pop_size=100,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(prob=1.0 / problem.n_var, eta=20),
        eliminate_duplicates=True,
    )


def make_mode(problem):
    if not HAVE_PYMOODE:
        raise RuntimeError(
            "pymoode is required for MODE (GDE3). "
            "Install it with: pip install pymoode"
        )
    return GDE3(
        pop_size=100,
        variant="DE/rand/1/bin",
        F=0.5,
        CR=0.9,
    )


def make_moead(problem):
    # MOEA/D requires a set of reference directions on the simplex.
    if problem.n_obj == 2:
        # n_partitions=99 -> 100 reference directions for bi-objective
        ref_dirs = get_reference_directions("uniform", 2, n_partitions=99)
    else:  # n_obj == 3
        # n_partitions=12 -> 91 reference directions for tri-objective
        ref_dirs = get_reference_directions("uniform", 3, n_partitions=12)

    return MOEAD(
        ref_dirs=ref_dirs,
        n_neighbors=20,
        prob_neighbor_mating=0.7,
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(prob=1.0 / problem.n_var, eta=20),
    )


ALGORITHM_FACTORIES = {
    "nsga2":  make_nsga2,
    "mode":   make_mode,
    "moead":  make_moead,
}


# Algorithms that cannot handle constraints natively in pymoo and
# therefore need the PenalizedProblem wrapper.
NEEDS_PENALTY_WRAPPER = {"moead"}


# ---------------------------------------------------------------------------
# Per-trial run.
# ---------------------------------------------------------------------------
def is_feasible(inner_problem, x_arr, tol=1e-6):
    """Return a boolean mask of rows of x_arr that satisfy all constraints."""
    if inner_problem.n_constr == 0:
        return np.ones(x_arr.shape[0], dtype=bool)
    mask = np.ones(x_arr.shape[0], dtype=bool)
    sub = {}
    for i, xi in enumerate(x_arr):
        sub.clear()
        inner_problem._evaluate(xi, sub)
        G = sub.get("G", None)
        if G is None:
            continue
        if np.any(np.asarray(G, dtype=float) > tol):
            mask[i] = False
    return mask


def evaluate_true_objectives(inner_problem, x_arr):
    """Evaluate the un-penalized objectives at each x in x_arr."""
    F = np.zeros((x_arr.shape[0], inner_problem.n_obj))
    sub = {}
    for i, xi in enumerate(x_arr):
        sub.clear()
        inner_problem._evaluate(xi, sub)
        F[i] = np.asarray(sub["F"], dtype=float)
    return F


def run_trial(algo_name: str, problem, seed: int, n_gen: int = 200):
    """Run one trial. Returns (front_F: np.ndarray, wallclock_seconds)."""
    factory = ALGORITHM_FACTORIES[algo_name]

    # For algorithms that can't handle constraints, present the
    # penalized version. We keep `problem` (the original constrained one)
    # for post-processing and feasibility filtering.
    if algo_name in NEEDS_PENALTY_WRAPPER:
        opt_problem = PenalizedProblem(problem, penalty=1e6)
    else:
        opt_problem = problem

    algorithm = factory(opt_problem)
    t0 = time.perf_counter()
    res = minimize(
        opt_problem,
        algorithm,
        ("n_gen", n_gen),
        seed=seed,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0

    if res.X is None or res.F is None:
        return np.zeros((0, problem.n_obj)), elapsed

    X = np.atleast_2d(res.X)

    if algo_name in NEEDS_PENALTY_WRAPPER:
        # For penalized algorithms, evaluate the TRUE objectives and
        # drop any infeasible candidates.
        feas = is_feasible(problem, X)
        if not np.any(feas):
            return np.zeros((0, problem.n_obj)), elapsed
        F = evaluate_true_objectives(problem, X[feas])
    else:
        F = np.atleast_2d(res.F)

    return F, elapsed


# ---------------------------------------------------------------------------
# Main driver.
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir", default=None,
        help="Directory for output CSVs (default: ../results relative to script).",
    )
    parser.add_argument(
        "--n-trials", type=int, default=30,
        help="Number of independent trials per (algorithm, problem) pair.",
    )
    parser.add_argument(
        "--n-gen", type=int, default=200,
        help="Number of generations per trial.",
    )
    parser.add_argument(
        "--problems", nargs="+", default=None,
        help="Subset of problems to run (e.g. --problems P1 P2). "
             "Default: all seven.",
    )
    parser.add_argument(
        "--algorithms", nargs="+", default=None,
        help="Subset of algorithms (nsga2, mode, moead). Default: all three.",
    )
    args = parser.parse_args()

    # Resolve results directory.  Default: <project>/results, where
    # <project> is the directory containing this script.
    here = os.path.dirname(os.path.abspath(__file__))
    results_dir = args.results_dir or os.path.join(here, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Filter problems and algorithms.
    problem_classes = ALL_PROBLEMS
    if args.problems is not None:
        wanted = {p.upper() for p in args.problems}
        problem_classes = [c for c in problem_classes if c.name in wanted]

    algorithms = args.algorithms or list(ALGORITHM_FACTORIES.keys())
    algorithms = [a.lower() for a in algorithms]

    if "mode" in algorithms and not HAVE_PYMOODE:
        print("WARNING: pymoode not installed; skipping MODE. "
              "Install with: pip install pymoode")
        algorithms = [a for a in algorithms if a != "mode"]

    # Timings CSV.
    timings_path = os.path.join(results_dir, "timings_metaheuristic.csv")
    with open(timings_path, "w") as f_timings:
        f_timings.write("algorithm,problem,seed,n_points,seconds\n")

        for problem_cls in problem_classes:
            problem = problem_cls()
            for algo_name in algorithms:
                print(f"\n=== {algo_name.upper()} on {problem.name} "
                      f"({args.n_trials} trials, {args.n_gen} gens) ===")
                for trial_idx in range(args.n_trials):
                    seed = 1000 + trial_idx
                    F, elapsed = run_trial(algo_name, problem, seed,
                                           n_gen=args.n_gen)
                    fname = (f"{algo_name}_{problem.name}"
                             f"_seed{seed}.csv")
                    fpath = os.path.join(results_dir, fname)
                    np.savetxt(fpath, F, delimiter=",")
                    f_timings.write(
                        f"{algo_name},{problem.name},{seed},"
                        f"{F.shape[0]},{elapsed:.4f}\n"
                    )
                    f_timings.flush()
                    if (trial_idx + 1) % 5 == 0 or trial_idx == args.n_trials - 1:
                        print(f"  trial {trial_idx + 1}/{args.n_trials} done "
                              f"({F.shape[0]} pts, {elapsed:.2f}s)")

    print(f"\nAll metaheuristic runs complete.  Timings: {timings_path}")


if __name__ == "__main__":
    main()