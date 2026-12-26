"""Sparse solutions of linear equations by 1-norm minimization (Exercise 2.2, Section 2.2).

A random 0/1 system with 50 equations, 500 variables and a hidden solution with 25 nonzeros in [-1, 1], as the hint
suggests, stored in data/sparse_solution.json (seed 0). The infinity-norm of Section 2.2 is minimized as well.
"""

import json
from pathlib import Path

import numpy as np
from _norms import minimize_norm

DATA = Path(__file__).resolve().parent.parent / "data" / "sparse_solution.json"


def solve():
    data = json.loads(DATA.read_text())
    A = np.array([[int(v) for v in row] for row in data["A"]], dtype=float)
    hidden = np.zeros(A.shape[1])
    hidden[: len(data["z"])] = data["z"]
    b = A @ hidden
    value, x = minimize_norm(A, b, 1)
    value_inf, _ = minimize_norm(A, b, float("inf"))
    return {
        "objective": value,
        "norm_inf": value_inf,
        "nonzeros": int((np.abs(x) > 1e-7).sum()),
        "distance_to_hidden": float(np.abs(x - hidden).max()),
    }


if __name__ == "__main__":
    print(solve())
