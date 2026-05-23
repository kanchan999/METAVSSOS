"""
Compute performance metrics from all collected Pareto fronts.

Reads:
    results/wcsm_<P>.csv          (MATLAB, deterministic, 1 file per problem)
    results/pssm_<P>.csv          (MATLAB)
    results/moment_sos_<P>.csv    (MATLAB)
    results/nsga2_<P>_seed<S>.csv (Python, 30 files per problem)
    results/mode_<P>_seed<S>.csv
    results/moead_<P>_seed<S>.csv

Writes:
    results/metrics_summary.csv
        algorithm, problem, mean_hv, std_hv, mean_spread, std_spread,
        mean_igd, std_igd, n_trials
    results/dominance_matrix.csv
        problem, algo_A, algo_B, dom_A_dominates_B  (per pair)
    results/reference_fronts/<P>.csv
        Constructed reference Pareto front used for IGD.
"""

from __future__ import annotations

import os
import glob
import re
import numpy as np
import pandas as pd
from collections import defaultdict


# ---------------------------------------------------------------------------
# Algorithm catalogue.
# ---------------------------------------------------------------------------
SOS_ALGORITHMS = ["wcsm", "pssm", "moment_sos"]
MA_ALGORITHMS  = ["nsga2", "mode", "moead"]
ALL_ALGORITHMS = SOS_ALGORITHMS + MA_ALGORITHMS

PROBLEMS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
PROBLEM_OBJ_DIM = {"P1": 3, "P2": 2, "P3": 2,
                   "P4": 2, "P5": 2, "P6": 3, "P7": 2, "P8": 2}


# ---------------------------------------------------------------------------
# Pareto-front utilities.
# ---------------------------------------------------------------------------
def non_dominated_mask(F: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows (minimization)."""
    if F.shape[0] == 0:
        return np.array([], dtype=bool)
    n = F.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        # Compare row i against all others vectorized.
        le = np.all(F <= F[i] + 1e-12, axis=1)
        lt = np.any(F < F[i] - 1e-12, axis=1)
        dominators = le & lt
        dominators[i] = False
        if np.any(dominators):
            keep[i] = False
    return keep


# ---------------------------------------------------------------------------
# Performance metrics.
# ---------------------------------------------------------------------------
def hypervolume(F: np.ndarray, ref: np.ndarray) -> float:
    """
    Hypervolume of front F bounded above by ref. Uses pymoo if available
    for speed; otherwise a Monte-Carlo fallback that works for any
    objective dimension.
    """
    if F.shape[0] == 0:
        return 0.0
    try:
        from pymoo.indicators.hv import HV
        return float(HV(ref_point=ref).do(F))
    except ImportError:
        pass

    # Closed-form 2D fallback.
    if F.shape[1] == 2:
        F_sorted = F[np.argsort(F[:, 0])]
        prev_y = ref[1]
        total = 0.0
        for x, y in F_sorted:
            if y >= prev_y:
                continue
            total += (ref[0] - x) * (prev_y - y)
            prev_y = y
        return total

    # Generic Monte-Carlo fallback (e.g. for 3D when pymoo missing).
    d = F.shape[1]
    lo = F.min(axis=0)
    box_vol = float(np.prod(ref - lo))
    if box_vol <= 0:
        return 0.0
    n_samples = 200_000
    rng = np.random.default_rng(0)
    samples = rng.uniform(lo, ref, size=(n_samples, d))
    # A sample is dominated if any point of F is component-wise <= sample.
    # Vectorize over F to keep memory bounded.
    dominated = np.zeros(n_samples, dtype=bool)
    chunk = 256
    for i in range(0, F.shape[0], chunk):
        F_chunk = F[i:i + chunk]
        # shape (n_samples, chunk, d)
        le = np.all(F_chunk[None, :, :] <= samples[:, None, :], axis=2)
        dominated |= np.any(le, axis=1)
    return box_vol * dominated.mean()


def spread(F: np.ndarray, true_front: np.ndarray | None = None) -> float:
    """
    Deb's spread metric Delta on a 2D or 3D front.
    For 2D: standard Deb (2002) formula.
    For 3D+: uses average nearest-neighbor distance variance (a common
    generalization).
    """
    if F.shape[0] < 2:
        return float("nan")

    if F.shape[1] == 2:
        # Sort by first objective.
        F_sorted = F[np.argsort(F[:, 0])]
        d = np.linalg.norm(np.diff(F_sorted, axis=0), axis=1)
        d_bar = d.mean()
        # Extreme-point distances.
        if true_front is not None and len(true_front) >= 2:
            tf_sorted = true_front[np.argsort(true_front[:, 0])]
            d_f = np.linalg.norm(F_sorted[0]  - tf_sorted[0])
            d_l = np.linalg.norm(F_sorted[-1] - tf_sorted[-1])
        else:
            d_f = d_l = 0.0
        N = F.shape[0]
        num = d_f + d_l + np.sum(np.abs(d - d_bar))
        den = d_f + d_l + (N - 1) * d_bar
        return num / den if den > 0 else float("nan")

    # 3D+: generalized spread using nearest-neighbor distance variance.
    nn = []
    for i in range(F.shape[0]):
        d_i = np.linalg.norm(F - F[i], axis=1)
        d_i[i] = np.inf
        nn.append(d_i.min())
    nn = np.asarray(nn)
    return float(nn.std() / nn.mean()) if nn.mean() > 0 else float("nan")


def igd(F: np.ndarray, true_front: np.ndarray) -> float:
    """Inverted Generational Distance from true_front to F."""
    if F.shape[0] == 0 or true_front.shape[0] == 0:
        return float("inf")
    dists = []
    for q in true_front:
        d_q = np.linalg.norm(F - q, axis=1)
        dists.append(d_q.min())
    return float(np.mean(dists))


def dominance(F_a: np.ndarray, F_b: np.ndarray) -> float:
    """% of points in F_b that are dominated by at least one point in F_a."""
    if F_b.shape[0] == 0:
        return 0.0
    if F_a.shape[0] == 0:
        return 0.0
    dominated_count = 0
    for q in F_b:
        le = np.all(F_a <= q + 1e-12, axis=1)
        lt = np.any(F_a < q - 1e-12, axis=1)
        if np.any(le & lt):
            dominated_count += 1
    return 100.0 * dominated_count / F_b.shape[0]


# ---------------------------------------------------------------------------
# CSV loading.
# ---------------------------------------------------------------------------
def load_front(path: str) -> np.ndarray:
    """Read a Pareto front CSV. Returns (0, d) if file is empty/missing."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 0))
    try:
        arr = np.loadtxt(path, delimiter=",", ndmin=2)
    except (ValueError, OSError):
        return np.zeros((0, 0))
    return arr


def load_all_fronts(results_dir: str) -> dict:
    """
    Load every result file under results_dir.
    Returns nested dict: out[problem][algorithm] is either a single front
    (for SOS) or a list of fronts (for MAs over 30 trials).
    """
    out = {p: defaultdict(list) for p in PROBLEMS}

    sos_pattern = re.compile(
        r"^(wcsm|pssm|moment_sos)_(P[1-8])\.csv$"
    )
    ma_pattern = re.compile(
        r"^(nsga2|mode|moead)_(P[1-8])_seed(\d+)\.csv$"
    )

    for fname in sorted(os.listdir(results_dir)):
        path = os.path.join(results_dir, fname)
        if not os.path.isfile(path):
            continue
        m = sos_pattern.match(fname)
        if m:
            algo, prob = m.group(1), m.group(2)
            front = load_front(path)
            out[prob][algo] = front  # single front, overwrite
            continue
        m = ma_pattern.match(fname)
        if m:
            algo, prob = m.group(1), m.group(2)
            front = load_front(path)
            out[prob][algo].append(front)

    return out


# ---------------------------------------------------------------------------
# Reference front construction.
# ---------------------------------------------------------------------------
def build_reference_front(per_problem: dict) -> np.ndarray:
    """
    Construct a reference Pareto front P* by pooling non-dominated points
    across ALL algorithms and ALL trials for a given problem.
    """
    pool = []
    for algo, data in per_problem.items():
        if isinstance(data, list):
            for F in data:
                if F.shape[0] > 0:
                    pool.append(F)
        else:
            if data.shape[0] > 0:
                pool.append(data)
    if not pool:
        return np.zeros((0, 0))
    pooled = np.vstack(pool)
    keep = non_dominated_mask(pooled)
    return pooled[keep]


# ---------------------------------------------------------------------------
# Reference-point construction for HV.
# ---------------------------------------------------------------------------
def reference_point(reference_front: np.ndarray, delta: float = 1.0) -> np.ndarray:
    """r_i = max_i front_i + delta."""
    if reference_front.shape[0] == 0:
        return np.zeros(0)
    return reference_front.max(axis=0) + delta


# ---------------------------------------------------------------------------
# Main pipeline.
# ---------------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(here, "results")
    ref_dir = os.path.join(results_dir, "reference_fronts")
    os.makedirs(ref_dir, exist_ok=True)

    fronts = load_all_fronts(results_dir)

    summary_rows = []
    dominance_rows = []

    for prob in PROBLEMS:
        d = PROBLEM_OBJ_DIM[prob]
        per_problem = fronts[prob]
        if not per_problem:
            print(f"[{prob}] no result files found, skipping.")
            continue

        # Reference front and HV reference point.
        ref_front = build_reference_front(per_problem)
        ref_pt = reference_point(ref_front)
        np.savetxt(os.path.join(ref_dir, f"{prob}.csv"),
                   ref_front, delimiter=",")
        print(f"\n[{prob}] reference front: {ref_front.shape[0]} points, "
              f"reference point = {ref_pt}")

        # Per-algorithm metrics.
        for algo in ALL_ALGORITHMS:
            data = per_problem.get(algo, None)
            if data is None:
                continue
            if algo in SOS_ALGORITHMS:
                fronts_list = [data] if data.shape[0] > 0 else []
            else:
                fronts_list = [F for F in data if F.shape[0] > 0]

            if not fronts_list:
                print(f"  {algo:>10s}: no valid runs")
                continue

            hv_vals, sp_vals, igd_vals = [], [], []
            for F in fronts_list:
                # Drop any rows that violate the HV reference (should be rare
                # if reference_point() was built from the same pool).
                mask = np.all(F <= ref_pt, axis=1)
                F_ok = F[mask]
                if F_ok.shape[0] == 0:
                    continue
                hv_vals.append(hypervolume(F_ok, ref_pt))
                sp_vals.append(spread(F_ok, ref_front))
                igd_vals.append(igd(F_ok, ref_front))

            if not hv_vals:
                continue

            summary_rows.append(dict(
                algorithm=algo,
                problem=prob,
                n_trials=len(fronts_list),
                mean_hv=np.mean(hv_vals),    std_hv=np.std(hv_vals),
                mean_spread=np.mean(sp_vals), std_spread=np.std(sp_vals),
                mean_igd=np.mean(igd_vals),   std_igd=np.std(igd_vals),
            ))
            print(f"  {algo:>10s}: HV {np.mean(hv_vals):.4f}"
                  f" ± {np.std(hv_vals):.4f},"
                  f"  spread {np.mean(sp_vals):.4f},"
                  f"  IGD {np.mean(igd_vals):.4f}"
                  f"  ({len(hv_vals)} runs)")

        # Inter-algorithm dominance — use the mean front per stochastic algo.
        algo_fronts = {}
        for algo in ALL_ALGORITHMS:
            data = per_problem.get(algo, None)
            if data is None:
                continue
            if algo in SOS_ALGORITHMS:
                if data.shape[0] > 0:
                    algo_fronts[algo] = data
            else:
                # Pool all 30 trials' non-dominated points -> single front.
                pooled = np.vstack([F for F in data if F.shape[0] > 0]) \
                    if data else np.zeros((0, d))
                if pooled.shape[0] > 0:
                    keep = non_dominated_mask(pooled)
                    algo_fronts[algo] = pooled[keep]

        for a in algo_fronts:
            for b in algo_fronts:
                if a == b:
                    continue
                dom = dominance(algo_fronts[a], algo_fronts[b])
                dominance_rows.append(dict(
                    problem=prob, algo_a=a, algo_b=b, dom_pct=dom,
                ))

    # Save outputs.
    summary_path = os.path.join(results_dir, "metrics_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    dom_path = os.path.join(results_dir, "dominance_matrix.csv")
    pd.DataFrame(dominance_rows).to_csv(dom_path, index=False)
    print(f"\nWrote {summary_path}")
    print(f"Wrote {dom_path}")


if __name__ == "__main__":
    main()
