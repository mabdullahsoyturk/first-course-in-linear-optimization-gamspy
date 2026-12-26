"""Projected subgradient optimization with three Polyak targets (SubgradProj.ipynb, Section 7.2).

The default instance of the notebook (seed 1114) and its three runs, which start at y = 0.
"""

from _subgradient import LagrangianDual


def solve():
    dual = LagrangianDual("subgrad_default")
    out = {"objective": dual.z}
    for target in (-0.02, 0.0, 0.1):
        values, _ = dual.run(target_rel=target)
        out[f"best_v_target_{target:+.2f}"] = max(values)
        out["first_v"] = values[0]
    return out


if __name__ == "__main__":
    print(solve())
