"""
Statistical tests on the metric summary.

For each metric (HV, spread, IGD) we apply the Friedman test across all
six algorithms over all seven problems. If the Friedman p-value is
significant (< 0.05), we apply Holm-Bonferroni post-hoc pairwise
comparisons against the best-ranking algorithm.

Reads:
    results/metrics_summary.csv

Writes:
    results/friedman_results.csv
        metric, statistic, p_value, n_algorithms, n_problems, significant
    results/posthoc_<metric>.csv
        algorithm, average_rank, p_holm, reject_h0
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, norm


METRICS = [
    ("hv",     "mean_hv",     False),   # higher is better
    ("spread", "mean_spread", True),    # lower is better
    ("igd",    "mean_igd",    True),    # lower is better
]


def average_ranks(df: pd.DataFrame, value_col: str,
                  lower_is_better: bool) -> pd.DataFrame:
    """
    Compute average rank per algorithm across problems.
    Pivots so that rows = problems, cols = algorithms.
    """
    pivot = df.pivot(index="problem", columns="algorithm",
                     values=value_col)
    # Drop any algorithm that's missing from any problem (e.g. PSSM on
    # tri-objective problems would otherwise distort the ranking).
    pivot = pivot.dropna(axis=1, how="any")
    if pivot.empty:
        return pd.DataFrame()

    # rankdata gives ascending ranks; invert if higher-is-better.
    rank_matrix = np.zeros_like(pivot.values)
    for i, row in enumerate(pivot.values):
        if lower_is_better:
            rank_matrix[i] = rankdata(row, method="average")
        else:
            rank_matrix[i] = rankdata(-row, method="average")
    ranks = pd.DataFrame(rank_matrix, index=pivot.index,
                         columns=pivot.columns)
    avg = ranks.mean(axis=0).sort_values()
    return avg.to_frame(name="average_rank")


def holm_pairwise(df_summary: pd.DataFrame, value_col: str,
                  lower_is_better: bool) -> pd.DataFrame:
    """
    Compare each algorithm against the best-ranking one using a Holm
    procedure on z-statistics derived from the rank differences.

    Uses Demsar (2006)'s formulation:
        z = (R_i - R_0) / sqrt(k*(k+1)/(6*N))
    where k = number of algorithms, N = number of problems.
    """
    pivot = df_summary.pivot(index="problem", columns="algorithm",
                             values=value_col)
    pivot = pivot.dropna(axis=1, how="any")
    if pivot.empty:
        return pd.DataFrame()

    k = pivot.shape[1]
    N = pivot.shape[0]
    if N < 2 or k < 2:
        return pd.DataFrame()

    rank_matrix = np.zeros_like(pivot.values, dtype=float)
    for i, row in enumerate(pivot.values):
        if lower_is_better:
            rank_matrix[i] = rankdata(row, method="average")
        else:
            rank_matrix[i] = rankdata(-row, method="average")
    avg_ranks = rank_matrix.mean(axis=0)
    algos = list(pivot.columns)

    # Find best (lowest avg rank).
    best_idx = int(np.argmin(avg_ranks))
    best_algo = algos[best_idx]

    # Compute z and p for each non-best algorithm.
    se = np.sqrt(k * (k + 1) / (6.0 * N))
    rows = []
    for i, algo in enumerate(algos):
        if i == best_idx:
            rows.append(dict(algorithm=algo, average_rank=avg_ranks[i],
                             z=0.0, p_raw=1.0))
            continue
        z = abs(avg_ranks[i] - avg_ranks[best_idx]) / se
        p_raw = 2 * (1 - norm.cdf(z))
        rows.append(dict(algorithm=algo, average_rank=avg_ranks[i],
                         z=z, p_raw=p_raw))

    df = pd.DataFrame(rows)
    # Holm correction over the non-best comparisons.
    nonbest = df[df.algorithm != best_algo].copy()
    nonbest = nonbest.sort_values("p_raw").reset_index(drop=True)
    m = len(nonbest)
    nonbest["p_holm"] = (nonbest["p_raw"] *
                        (m - nonbest.index.to_series())).clip(upper=1.0)
    # Enforce monotonicity (Holm step-down).
    p_arr = nonbest["p_holm"].to_numpy().copy()
    for j in range(1, len(p_arr)):
        p_arr[j] = max(p_arr[j], p_arr[j - 1])
    nonbest["p_holm"] = p_arr
    nonbest["reject_h0"] = nonbest["p_holm"] < 0.05

    # Merge back the best row.
    best_row = df[df.algorithm == best_algo].copy()
    best_row["p_holm"] = float("nan")
    best_row["reject_h0"] = False
    out = pd.concat([best_row, nonbest], ignore_index=True)
    out = out.sort_values("average_rank").reset_index(drop=True)
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(here, "results")
    summary_path = os.path.join(results_dir, "metrics_summary.csv")

    if not os.path.exists(summary_path):
        raise FileNotFoundError(
            f"{summary_path} not found. Run compute_metrics.py first."
        )
    df = pd.read_csv(summary_path)

    friedman_rows = []
    for metric_name, col, lower_is_better in METRICS:
        pivot = df.pivot(index="problem", columns="algorithm", values=col)
        pivot = pivot.dropna(axis=1, how="any")
        k = pivot.shape[1]
        N = pivot.shape[0]
        if k < 3 or N < 2:
            print(f"[{metric_name}] insufficient data for Friedman "
                  f"(k={k}, N={N}); skipping.")
            continue
        stat, p = friedmanchisquare(*[pivot[c].values for c in pivot.columns])
        friedman_rows.append(dict(
            metric=metric_name,
            statistic=stat,
            p_value=p,
            n_algorithms=k,
            n_problems=N,
            significant=p < 0.05,
        ))
        print(f"[{metric_name}] Friedman chi2 = {stat:.4f}, "
              f"p = {p:.4g}, k = {k}, N = {N}, "
              f"significant = {p < 0.05}")

        if p < 0.05:
            post = holm_pairwise(df, col, lower_is_better)
            outpath = os.path.join(results_dir, f"posthoc_{metric_name}.csv")
            post.to_csv(outpath, index=False)
            print(f"  -> wrote {outpath}")

    pd.DataFrame(friedman_rows).to_csv(
        os.path.join(results_dir, "friedman_results.csv"), index=False
    )
    print(f"\nWrote {os.path.join(results_dir, 'friedman_results.csv')}")


if __name__ == "__main__":
    main()
