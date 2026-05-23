"""
Generate LaTeX tables ready for paste into Section 4 of the manuscript.

Reads:
    results/metrics_summary.csv
    results/dominance_matrix.csv
    results/friedman_results.csv
    results/posthoc_*.csv
    results/timings_sos.csv
    results/timings_metaheuristic.csv

Writes:
    results/tables/table_hv.tex
    results/tables/table_spread.tex
    results/tables/table_igd.tex
    results/tables/table_runtime.tex
    results/tables/table_friedman.tex
    results/tables/table_posthoc_<metric>.tex
    results/tables/table_dominance_<problem>.tex   (one per problem)
"""

from __future__ import annotations

import os
import pandas as pd
import numpy as np


ALGO_LABELS = {
    "wcsm":       "WCSM",
    "pssm":       "PSSM",
    "moment_sos": "Moment-SOS",
    "nsga2":      "NSGA-II",
    "mode":       "MODE",
    "moead":      "MOEA/D",
}
ALGO_ORDER = ["wcsm", "pssm", "moment_sos", "nsga2", "mode", "moead"]
PROBLEMS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]


def fmt(x, digits=4):
    """Format a number or '—' for NaN/missing."""
    if pd.isna(x):
        return "---"
    return f"{x:.{digits}f}"


def fmt_mean_std(m, s, digits=4):
    if pd.isna(m):
        return "---"
    if pd.isna(s):
        return fmt(m, digits)
    return f"{m:.{digits}f} $\\pm$ {s:.{digits}f}"


def make_metric_table(df: pd.DataFrame, metric_col: str, std_col: str,
                      caption: str, label: str,
                      lower_is_better: bool) -> str:
    """
    Build a problem-x-algorithm table, bolding the best in each row.
    """
    pivot_m = df.pivot(index="problem", columns="algorithm",
                       values=metric_col).reindex(PROBLEMS)
    pivot_s = df.pivot(index="problem", columns="algorithm",
                       values=std_col).reindex(PROBLEMS)
    pivot_m = pivot_m.reindex(columns=ALGO_ORDER)
    pivot_s = pivot_s.reindex(columns=ALGO_ORDER)

    header = " & ".join([ALGO_LABELS[a] for a in ALGO_ORDER])
    lines = [
        r"\begin{table}[htbp!]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\small",
        "\\begin{tabular}{l" + "c" * len(ALGO_ORDER) + "}",
        r"\toprule",
        "Problem & " + header + r" \\",
        r"\midrule",
    ]
    for prob in PROBLEMS:
        row = pivot_m.loc[prob]
        std = pivot_s.loc[prob]

        # Identify the best non-NaN entry.
        valid = row.dropna()
        if not valid.empty:
            best_value = valid.min() if lower_is_better else valid.max()
        else:
            best_value = None

        cells = []
        for a in ALGO_ORDER:
            v = row[a]
            s = std[a]
            if pd.isna(v):
                cells.append("---")
            else:
                text = fmt_mean_std(v, s)
                if best_value is not None and abs(v - best_value) < 1e-9:
                    text = "\\textbf{" + text + "}"
                cells.append(text)
        lines.append(prob + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def make_friedman_table(df: pd.DataFrame, caption: str,
                         label: str) -> str:
    lines = [
        r"\begin{table}[htbp!]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Metric & Friedman $\chi^2$ & $p$-value & $k$ & Significant ($p<0.05$) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        sig = "Yes" if r["significant"] else "No"
        lines.append(
            f"{r['metric'].upper()} & {r['statistic']:.4f} & "
            f"{r['p_value']:.4g} & {int(r['n_algorithms'])} & {sig} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def make_posthoc_table(df: pd.DataFrame, metric: str) -> str:
    lines = [
        r"\begin{table}[htbp!]",
        r"\centering",
        f"\\caption{{Post-hoc Holm comparison against the best-ranking "
        f"algorithm for the {metric.upper()} metric. Rejection of $H_0$ "
        f"at the 5\\% level means the algorithm's average rank is "
        f"significantly worse than the best.}}",
        f"\\label{{tab:posthoc_{metric}}}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Algorithm & Average Rank & $p_{\text{Holm}}$ & Reject $H_0$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        algo = ALGO_LABELS.get(r["algorithm"], r["algorithm"])
        p_holm = "---" if pd.isna(r["p_holm"]) else f"{r['p_holm']:.4g}"
        reject = "---" if pd.isna(r["p_holm"]) else (
            "Yes" if r["reject_h0"] else "No"
        )
        lines.append(
            f"{algo} & {r['average_rank']:.3f} & {p_holm} & {reject} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def make_dominance_table(df: pd.DataFrame, prob: str) -> str:
    sub = df[df.problem == prob]
    algos = ALGO_ORDER
    lines = [
        r"\begin{table}[htbp!]",
        r"\centering",
        f"\\caption{{Inter-algorithm dominance (\\%) on Problem {prob}. "
        f"Entry $(A, B)$ is the percentage of $B$'s solutions dominated "
        f"by at least one of $A$'s.}}",
        f"\\label{{tab:dom_{prob.lower()}}}",
        r"\small",
        "\\begin{tabular}{l" + "c" * len(algos) + "}",
        r"\toprule",
        "$A \\downarrow$  / $B \\rightarrow$ & "
        + " & ".join(ALGO_LABELS[a] for a in algos) + r" \\",
        r"\midrule",
    ]
    for a in algos:
        cells = []
        for b in algos:
            if a == b:
                cells.append("---")
            else:
                row = sub[(sub.algo_a == a) & (sub.algo_b == b)]
                if row.empty:
                    cells.append("---")
                else:
                    cells.append(f"{row.dom_pct.values[0]:.1f}")
        lines.append(ALGO_LABELS[a] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def make_runtime_table(sos_t: pd.DataFrame, ma_t: pd.DataFrame) -> str:
    rows = []
    for prob in PROBLEMS:
        row = {"problem": prob}
        for a in ALGO_ORDER:
            if a in ["wcsm", "pssm", "moment_sos"]:
                hit = sos_t[(sos_t.algorithm == a) & (sos_t.problem == prob)]
                row[a] = hit["seconds"].values[0] if not hit.empty else None
            else:
                hit = ma_t[(ma_t.algorithm == a) & (ma_t.problem == prob)]
                row[a] = hit["seconds"].mean() if not hit.empty else None
        rows.append(row)
    df = pd.DataFrame(rows)
    lines = [
        r"\begin{table}[htbp!]",
        r"\centering",
        r"\caption{Wall-clock runtime (seconds). SOS-based methods are "
        r"deterministic and run once per problem; metaheuristic times are "
        r"averaged over 30 trials.}",
        r"\label{tab:runtime}",
        r"\small",
        "\\begin{tabular}{l" + "c" * len(ALGO_ORDER) + "}",
        r"\toprule",
        "Problem & " + " & ".join(ALGO_LABELS[a] for a in ALGO_ORDER) + r" \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        cells = [fmt(r[a], 2) if r[a] is not None else "---"
                 for a in ALGO_ORDER]
        lines.append(r["problem"] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(here, "results")
    tables_dir = os.path.join(results_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    def write(name, content):
        p = os.path.join(tables_dir, name)
        with open(p, "w") as f:
            f.write(content + "\n")
        print(f"wrote {p}")

    # ---- Metric tables ----
    summary = pd.read_csv(os.path.join(results_dir, "metrics_summary.csv"))
    write("table_hv.tex",
          make_metric_table(summary, "mean_hv", "std_hv",
                            "Hypervolume (higher is better). "
                            "Best per row is bold.",
                            "tab:hv", lower_is_better=False))
    write("table_spread.tex",
          make_metric_table(summary, "mean_spread", "std_spread",
                            "Spread $\\Delta$ (lower is better). "
                            "Best per row is bold.",
                            "tab:spread", lower_is_better=True))
    write("table_igd.tex",
          make_metric_table(summary, "mean_igd", "std_igd",
                            "Inverted Generational Distance (lower is "
                            "better). Best per row is bold.",
                            "tab:igd", lower_is_better=True))

    # ---- Friedman + post-hoc ----
    friedman_path = os.path.join(results_dir, "friedman_results.csv")
    if os.path.exists(friedman_path):
        fried = pd.read_csv(friedman_path)
        write("table_friedman.tex",
              make_friedman_table(fried, "Friedman test results over the "
                                  "seven benchmark problems.",
                                  "tab:friedman"))
        for metric_name in ["hv", "spread", "igd"]:
            ph_path = os.path.join(results_dir, f"posthoc_{metric_name}.csv")
            if os.path.exists(ph_path):
                ph = pd.read_csv(ph_path)
                write(f"table_posthoc_{metric_name}.tex",
                      make_posthoc_table(ph, metric_name))

    # ---- Dominance ----
    dom_path = os.path.join(results_dir, "dominance_matrix.csv")
    if os.path.exists(dom_path):
        dom = pd.read_csv(dom_path)
        for prob in PROBLEMS:
            write(f"table_dominance_{prob}.tex",
                  make_dominance_table(dom, prob))

    # ---- Runtime ----
    sos_t_path = os.path.join(results_dir, "timings_sos.csv")
    ma_t_path  = os.path.join(results_dir, "timings_metaheuristic.csv")
    if os.path.exists(sos_t_path) and os.path.exists(ma_t_path):
        write("table_runtime.tex",
              make_runtime_table(pd.read_csv(sos_t_path),
                                  pd.read_csv(ma_t_path)))

    print(f"\nAll tables written to {tables_dir}")


if __name__ == "__main__":
    main()
