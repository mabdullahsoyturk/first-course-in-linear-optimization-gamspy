"""Perturbation of the right-hand side stops the cycle on Hoffman's circle (Exercise 4.5).

The notebook perturbs b symbolically by A_beta (eps, eps^2)'. The same perturbation is made here with eps = 0.01,
which is small enough to give the same pivots. One pivot reaches an optimal basis, so the unperturbed problem has
optimal value zero.
"""

import numpy as np
from _circle import circle
from _pivot_tools import PivotTools


def solve():
    a, b, c = circle(5)
    eps = 0.01
    start = [0, 1]
    basis = np.array(a)[:, start]
    lp = PivotTools(a, np.array(b) + basis @ [eps, eps**2], c, beta=start)
    status = lp.simplex()
    values = [value for _, value in lp.path]
    lp.b = np.array(b)
    lp.algebra()
    return {
        "status": status,
        "objective": lp.objval,
        "bases": [list(basis) for basis, _ in lp.path],
        "decreasing": all(u > v for u, v in zip(values, values[1:])),
    }


if __name__ == "__main__":
    print(solve())
