"""Feasibility cuts in subgradient optimization, started at y = 0 where the subproblem is unbounded (Exercise 7.6 d).

The instance of Figure 7.4 with three step-size rules and 60 iterations each. The path depends on the rays that are
found, so only the bound property and the existence of cuts are comparable with other implementations.
"""

from _subgradient import LagrangianDual


def solve():
    dual = LagrangianDual("subgrad_figure_7_4")
    out = {"objective": dual.z}
    for step in ("Polyak", "Harmonic", "Constant"):
        values, cuts = dual.run(maxit=60, step=step, feasibility_cuts=True)
        assert max(values) <= dual.z + 1e-7
        out[step.lower()] = {
            "iterations": len(values),
            "first_v": values[0],
            "best_v": max(values),
            "cuts_needed": cuts > 0,
            "cuts": cuts,
        }
    return out


if __name__ == "__main__":
    print(solve())
