"""Subgradient optimization with harmonic and Polyak steps, relaxed equations (SubgradProj.ipynb, Figure 7.5).

Instance with InequalityConstraint=False, n=100, d=60, m=30 and seed=3, started at y = 0. The multipliers are free, so
there is no projection. The book counts how often v goes down in the first 50 iterations.
"""

from _subgradient import LagrangianDual


def solve():
    dual = LagrangianDual("subgrad_figure_7_5")
    out = {"objective": dual.z}
    for step in ("Harmonic", "Polyak"):
        values, _ = dual.run(maxit=50, step=step)
        out[step.lower()] = {
            "first_v": values[0],
            "best_v": max(values),
            "decreases": sum(v < u for u, v in zip(values, values[1:])),
        }
    return out


if __name__ == "__main__":
    print(solve())
