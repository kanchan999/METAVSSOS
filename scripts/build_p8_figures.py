"""
Compute the true Pareto front for P8 via direct QP scalarization,
verify the problem characteristics, and generate the manuscript
figures (solution-space + Pareto-front in objective space).

This is a sanity check: since P8's objectives are convex quadratics
on a convex feasible set, the Pareto curve is smooth and convex, and
weighted-sum scalarization recovers it exactly. We solve
    min_w lambda * f1(w) + (1 - lambda) * f2(w)
    s.t. -1 <= w_i <= 1,   w'w <= 2
for lambda in [0, 1] using scipy.optimize, producing the reference
Pareto curve and a feasible-image scatter for the manuscript figures.
"""

from __future__ import annotations
import os
import numpy as np
from scipy.optimize import minimize


# P8 constants (must match problems.py exactly).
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


def f1(w):
    return float(w @ Q @ w - 2.0 * (q @ w) + c)


def f2(w):
    return float(w @ (rho * w))


def f_combined(w, lam):
    return lam * f1(w) + (1.0 - lam) * f2(w)


def grad_combined(w, lam):
    g1 = 2.0 * (Q @ w) - 2.0 * q
    g2 = 2.0 * (rho * w)
    return lam * g1 + (1.0 - lam) * g2


def solve_scalarization(lam):
    """Solve  min lam*f1(w) + (1-lam)*f2(w)  on box + ball."""
    w0 = np.zeros(5)
    bounds = [(-1.0, 1.0)] * 5
    # Inequality constraint: w'w <= 2  =>  2 - w'w >= 0
    cons = [{"type": "ineq",
             "fun": lambda w: 2.0 - w @ w,
             "jac": lambda w: -2.0 * w}]
    res = minimize(f_combined, w0,
                   args=(lam,), jac=grad_combined,
                   bounds=bounds, constraints=cons,
                   method="SLSQP",
                   options={"ftol": 1e-12, "maxiter": 500})
    return res.x, f1(res.x), f2(res.x)


def main():
    # Trace the Pareto curve by sweeping lambda.
    lambdas = np.linspace(0.0, 1.0, 200)
    pareto = []
    for lam in lambdas:
        _, v1, v2 = solve_scalarization(lam)
        pareto.append((v1, v2))
    pareto = np.array(pareto)

    # Sample random feasible weights for the background "feasible image"
    # cloud in objective space.
    rng = np.random.default_rng(0)
    cloud_size = 20_000
    samples = rng.uniform(-1.0, 1.0, size=(cloud_size * 3, 5))
    norms = np.einsum("ij,ij->i", samples, samples)
    feasible_w = samples[norms <= 2.0][:cloud_size]
    print(f"Drew {len(feasible_w)} feasible weight vectors.")

    F = np.array([(f1(w), f2(w)) for w in feasible_w])
    print(f"f1 range: [{F[:, 0].min():.4f}, {F[:, 0].max():.4f}]")
    print(f"f2 range: [{F[:, 1].min():.4f}, {F[:, 1].max():.4f}]")
    print(f"Pareto front f1: [{pareto[:, 0].min():.4f}, {pareto[:, 0].max():.4f}]")
    print(f"Pareto front f2: [{pareto[:, 1].min():.4f}, {pareto[:, 1].max():.4f}]")

    # Extreme endpoints, for the manuscript text.
    w_min_f1, _, _ = solve_scalarization(1.0)
    w_min_f2, _, _ = solve_scalarization(0.0)
    print("\nWeight at lam=1 (min f1, max f2):", w_min_f1)
    print(f"   -> f1 = {f1(w_min_f1):.4f},  f2 = {f2(w_min_f1):.4f}")
    print("Weight at lam=0 (min f2, max f1):", w_min_f2)
    print(f"   -> f1 = {f1(w_min_f2):.4f},  f2 = {f2(w_min_f2):.4f}")

    # --- Figures ---
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
    })

    # 1) Solution-space projection: feasible region's footprint in (w_1, w_2)
    #    with the other three coordinates marginalised out by sampling.
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.scatter(feasible_w[:, 0], feasible_w[:, 1],
               s=2, color="#7FC97F", alpha=0.35, rasterized=True,
               label="Feasible projection")
    # Outline of box.
    ax.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1],
            "--", color="#D62728", lw=1.6, label=r"$|w_i| \leq 1$ box")
    # 2D slice of the ball constraint: in the (w1, w2) plane with
    # w3 = w4 = w5 = 0 we have w1^2 + w2^2 <= 2.
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.sqrt(2) * np.cos(theta), np.sqrt(2) * np.sin(theta),
            "-.", color="#D62728", lw=1.4, alpha=0.65,
            label=r"$w_1^2+w_2^2 \leq 2$ slice")
    ax.set_xlabel(r"$w_1$  (bmi)")
    ax.set_ylabel(r"$w_2$  ($\mathrm{s}_5$)")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", fontsize=10, frameon=True)
    plt.tight_layout()
    out = "p8_solution_space.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out}")

    # 2) Pareto front in objective space.
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    # Zoom on the Pareto-relevant region. Show the feasible cloud only
    # within the relevant window, otherwise the front is invisible.
    f1_max = 2.5
    f2_max = 0.45
    mask = (F[:, 0] <= f1_max) & (F[:, 1] <= f2_max)
    ax.scatter(F[mask, 0], F[mask, 1], s=2, color="#9ECAE1", alpha=0.5,
               rasterized=True, label="Feasible Image")
    # Sort the Pareto curve by f1 for clean plotting.
    order = np.argsort(pareto[:, 0])
    ax.plot(pareto[order, 0], pareto[order, 1],
            color="#D62728", lw=2.4, label="Pareto Front", zorder=3)
    ax.set_xlabel(r"$f_1(w)$  (Mean Squared Error)")
    ax.set_ylabel(r"$f_2(w)$  (Complexity $\|w\|_2^2$)")
    ax.set_xlim(0.4, f1_max)
    ax.set_ylim(-0.02, f2_max)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    out = "p8_pareto_front.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")

    # Save the true Pareto front so compute_metrics can use it as P^*.
    np.savetxt("p8_true_pareto.csv",
               pareto[order], delimiter=",")
    print("Saved p8_true_pareto.csv")


if __name__ == "__main__":
    main()