"""Two-phase simplex algorithm written with the pivot tools (Exercise 4.1).

Phase one appends the artificial column -A_beta 1 with cost one, pivots it into the basis in place of the most
negative basic variable and minimizes it. The examples cover all outcomes; the last ones start pivot_example.ipynb
from several bases, of which (0, 2, 3, 5) is not feasible.
"""

import numpy as np
from _pivot_tools import TOL, PivotTools

EXAMPLES = {
    "optimal": ([[1, 1, 1, 0], [1, -1, 0, 1]], [4, 2], [-2, -1, 0, 0], [2, 3]),
    "infeasible": ([[1, 1, 1, 0], [1, 1, 0, -1]], [1, 2], [1, 1, 0, 0], [2, 3]),
    "unbounded": ([[1, -1, 1, 0], [-1, 1, 0, 1]], [1, 2], [-1, -1, 0, 0], [2, 3]),
}
PIVOT_EXAMPLE = (
    [[1, 2, 1, 0, 0, 0], [3, 1, 0, 1, 0, 0], [1.5, 1.5, 0, 0, 1, 0], [0, 1, 0, 0, 0, 1]],
    [7, 9, 6, 3.3],
    [6, 7, -2, 0, 4, 4.5],
)


def two_phase_simplex(A, b, c, beta):
    lp = PivotTools(A, b, c, beta, extra_columns=1)
    lp.algebra()
    n = lp.n
    if lp.xbar.min() < -TOL:
        artificial, costs = n, lp.c.copy()
        leaving = min(lp.beta, key=lambda k: lp.xbar[k])
        lp.c[:] = 0
        lp.append(-lp.A[:, lp.beta].sum(axis=1), 1)
        lp.swap(artificial, leaving)
        assert lp.simplex(prefer=artificial) == "optimal"
        if lp.objval > 1e-7:
            return {"status": "infeasible", "phase_one": lp.objval}
        assert artificial not in lp.beta
        lp.eta.remove(artificial)
        lp.n = n
        lp.A[:, artificial] = 0
        lp.c = np.array(costs)
    status = lp.simplex()
    if status == "unbounded":
        return {"status": status, "ray": lp.zbar.tolist(), "ray_cost": float(lp.c[:n] @ lp.zbar)}
    return {"status": status, "objective": lp.objval, "x": lp.xbar.tolist()}


def solve():
    out = {name: two_phase_simplex(*data) for name, data in EXAMPLES.items()}
    out["pivot_example"] = [
        two_phase_simplex(*PIVOT_EXAMPLE, beta)["objective"] for beta in ([0, 1, 3, 5], [2, 3, 4, 5], [0, 2, 3, 5])
    ]
    return out


if __name__ == "__main__":
    print(solve())
