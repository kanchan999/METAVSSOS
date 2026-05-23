"""
Build the P8 (sparse polynomial regression model selection) problem
constants from the sklearn diabetes dataset.

Steps:
    1. Load diabetes (10 features, 442 samples) and standardize.
    2. Build the quadratic feature map (10 originals + 10*11/2 = 65 pairwise
       products and squares = 75 features).
    3. Pick the 5 features with highest absolute marginal correlation
       against the standardized target.
    4. Build Q = Phi^T Phi / m, q = Phi^T y / m, c = y^T y / m.
    5. Pretty-print these constants in Python (for problems.py) and
       MATLAB (for p8.m) formats.

Run once on the author's machine; the printed constants are then
baked into the problem files. This keeps every problem deterministic
and removes any runtime dependence on sklearn from the actual
benchmark code.
"""

from __future__ import annotations
import numpy as np
from sklearn.datasets import load_diabetes


def build_quadratic_features(X):
    """
    Given (m, p) standardized X, return (m, p + p*(p+1)/2) matrix with
    originals followed by all pairwise products including squares
    (x_i x_j for i <= j), plus a list of human-readable feature names.
    """
    m, p = X.shape
    cols = [X.copy()]
    names = [f"x{i}" for i in range(p)]
    for i in range(p):
        for j in range(i, p):
            cols.append((X[:, i] * X[:, j]).reshape(-1, 1))
            if i == j:
                names.append(f"x{i}^2")
            else:
                names.append(f"x{i}*x{j}")
    return np.hstack(cols), names


def standardize(v):
    return (v - v.mean()) / v.std(ddof=0)


def main():
    data = load_diabetes()
    X_raw, y_raw = data.data, data.target
    feat_names = list(data.feature_names)
    print(f"Loaded diabetes: m={X_raw.shape[0]}, p={X_raw.shape[1]}")
    print("Original feature names:", feat_names)

    # Standardize features and target (zero mean, unit variance).
    X = np.column_stack([standardize(X_raw[:, k]) for k in range(X_raw.shape[1])])
    y = standardize(y_raw)

    # Build full quadratic feature map.
    Phi_full, full_names = build_quadratic_features(X)
    # Replace generic names with diabetes feature names.
    pretty_names = []
    for nm in full_names:
        if "*" in nm:
            i, j = nm[1:].split("*x")
            pretty_names.append(f"{feat_names[int(i)]} * {feat_names[int(j)]}")
        elif "^2" in nm:
            i = nm[1:-2]
            pretty_names.append(f"{feat_names[int(i)]}^2")
        else:
            i = nm[1:]
            pretty_names.append(feat_names[int(i)])

    # Marginal correlation with y for each column of Phi_full.
    corrs = np.array([np.corrcoef(Phi_full[:, k], y)[0, 1]
                       for k in range(Phi_full.shape[1])])
    abs_corrs = np.abs(corrs)
    top5_idx = np.argsort(abs_corrs)[::-1][:5]
    print("\nTop-5 features by |corr with y|:")
    for rank, idx in enumerate(top5_idx, start=1):
        print(f"  {rank}. {pretty_names[idx]:<25} corr = {corrs[idx]:+.4f}")

    Phi = Phi_full[:, top5_idx]
    m = Phi.shape[0]
    Q = (Phi.T @ Phi) / m
    q = (Phi.T @ y) / m
    c = float((y @ y) / m)

    # Feature-specific complexity weights:
    #   rho_i = 1 for original-feature (non-product, non-square) terms
    #   rho_i = 2 for interaction or squared terms
    rho = np.array([
        1.0 if ("*" not in full_names[idx] and "^2" not in full_names[idx])
        else 2.0
        for idx in top5_idx
    ])
    print("\nComplexity weights rho:", rho.tolist())

    np.set_printoptions(precision=10, suppress=True)
    print("\n=== Constants ===")
    print("Q =")
    print(Q)
    print("\nq =")
    print(q)
    print("\nc =", c)
    print("rho =", rho)

    # --- Python emission (paste into problems.py) ---
    print("\n\n--- PYTHON SNIPPET ---")
    print("    Q = np.array([")
    for i in range(5):
        row = ", ".join(f"{Q[i, j]: .8f}" for j in range(5))
        comma = "," if i < 4 else ""
        print(f"        [{row}]{comma}")
    print("    ])")
    print("    q = np.array([" + ", ".join(f"{qi:+.8f}" for qi in q) + "])")
    print(f"    c = {c:.8f}")
    print("    rho = np.array([" + ", ".join(f"{r}" for r in rho) + "])")

    # --- MATLAB emission (paste into p8.m) ---
    print("\n\n--- MATLAB SNIPPET ---")
    print("    Q = [...")
    for i in range(5):
        row = " ".join(f"{Q[i, j]: .8f}" for j in range(5))
        suffix = ";" if i < 4 else ""
        print(f"        {row}{suffix} ...")
    print("    ];")
    print("    q = [" + " ".join(f"{qi:+.8f}" for qi in q) + "]';")
    print(f"    c = {c:.8f};")
    print("    rho = [" + " ".join(f"{r}" for r in rho) + "];")

    # Save constants as npz too in case we want them later.
    np.savez("p8_constants.npz",
             Q=Q, q=q, c=c, rho=rho,
             feature_names=[pretty_names[idx] for idx in top5_idx])


if __name__ == "__main__":
    main()