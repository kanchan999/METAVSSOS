"""
Generate the introduction figure for the manuscript: a generic
2D bi-objective Pareto front showing Pareto-optimal solutions
(filled blue points along the front) vs.\ dominated solutions
(hollow points scattered above).
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def main():
    rng = np.random.default_rng(7)

    # ----- Pareto front: a smooth convex-decreasing curve -----
    # Use f2 = 1/(1 + f1) shape, scaled to look like the example.
    t = np.linspace(0.05, 0.95, 200)
    front_x = 1.0 + 6.0 * t
    front_y = 6.5 / (1.0 + 6.0 * t) - 0.2

    # Sampled Pareto points along the curve (8 points).
    sample_t = np.linspace(0.10, 0.90, 10)
    pareto_x = 1.0 + 6.0 * sample_t
    pareto_y = 6.5 / (1.0 + 6.0 * sample_t) - 0.2

    # ----- Dominated solutions: scatter above the front -----
    # Generate random points that lie above the front curve.
    n_dom = 20
    dom_x = []
    dom_y = []
    while len(dom_x) < n_dom:
        x = rng.uniform(1.5, 7.0)
        y = rng.uniform(0.5, 6.0)
        y_front = 6.5 / (1.0 + (x - 1.0)) - 0.2
        # Require the candidate to be clearly above the front.
        if y > y_front + 0.4:
            dom_x.append(x)
            dom_y.append(y)

    # ----- Plot -----
    fig, ax = plt.subplots(figsize=(6.5, 5.0))

    # Pareto front curve.
    ax.plot(front_x, front_y, color="black", lw=1.4, zorder=2)

    # Pareto-optimal points (filled blue).
    ax.scatter(pareto_x, pareto_y,
               s=140, facecolor="green", edgecolor="black",
               linewidth=1.2, zorder=4, label="Pareto-optimal (non-dominated)")

    # Dominated points (hollow).
    ax.scatter(dom_x, dom_y,
               s=140, facecolor="white", edgecolor="black",
               linewidth=1.2, zorder=3, label="Dominated")

    # ----- Axes styling -----
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(-1.8, 7.5)

    # Hide all spines (we'll draw arrows manually).
    for s in ax.spines.values():
        s.set_visible(False)

    # X-axis arrow at y = -0.3
    ax.annotate("", xy=(7.8, -0.3), xytext=(0.7, -0.3),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="black"))
    # Y-axis arrow at x = 0.7
    ax.annotate("", xy=(0.7, 7.3), xytext=(0.7, -0.3),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="black"))

    # Axis labels in italic.
    ax.text(7.7, -0.7, r"$\mathit{Minimize}\ f_1(x)$",
            ha="right", va="top", fontsize=12)
    ax.text(0.5, 7.4, r"$\mathit{Minimize}\ f_2(x)$",
            ha="left", va="bottom", fontsize=12)

    # "improve" arrow on x-axis (pointing left = improving f1).
    ax.annotate("", xy=(1.0, -1.3), xytext=(2.8, -1.3),
                arrowprops=dict(arrowstyle="->", lw=1.3,
                                color="#2A9D8F"))
    ax.text(1.9, -1.55, "improve", ha="center", va="top",
            fontsize=10, color="#2A9D8F")

    # "improve" arrow on y-axis (pointing down = improving f2).
    ax.annotate("", xy=(0.30, 1.0), xytext=(0.30, 2.8),
                arrowprops=dict(arrowstyle="->", lw=1.3,
                                color="#2A9D8F"))
    ax.text(0.15, 1.9, "improve", ha="right", va="center",
            fontsize=10, color="#2A9D8F", rotation=90)

    # Legend in upper-right.
    ax.legend(loc="upper right", frameon=False, fontsize=10)

    # Remove tick marks.
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()

    out_png = "Pareto-optimal-solutions.png"
    out_pdf = "Pareto-optimal-solutions.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight",
                facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()