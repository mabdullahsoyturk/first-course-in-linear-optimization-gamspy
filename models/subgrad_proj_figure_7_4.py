"""Subgradient optimization with harmonic and Polyak steps, relaxed inequalities (SubgradProj.ipynb, Figure 7.4).

Instance with MixedSignA=True, d=200 and seed=25, started with the smart initialization, 250 iterations.
"""

from _subgradient import LagrangianDual


def solve():
    dual = LagrangianDual("subgrad_figure_7_4")
    harmonic, _ = dual.run(maxit=250, step="Harmonic", smart_start=True)
    polyak, _ = dual.run(maxit=250, smart_start=True)
    return {
        "objective": dual.z,
        "harmonic_best": max(harmonic),
        "polyak_best": max(polyak),
        "lower_bounds": max(harmonic + polyak) <= dual.z + 1e-7,
        "polyak_closer": max(polyak) > max(harmonic),
    }


if __name__ == "__main__":
    print(solve())
