"""Minimum-weight perfect matching in a bipartite graph as an LP (Corollary 8.11), with made-up weights.

The constraint matrix is totally unimodular, so the simplex algorithm returns a 0/1 solution.
"""

import gamspy as gp

WEIGHTS = [
    [13, 21, 7, 18, 9, 30],
    [11, 5, 24, 16, 27, 8],
    [25, 14, 19, 4, 12, 17],
    [6, 23, 15, 20, 10, 22],
    [28, 9, 13, 26, 3, 11],
    [17, 12, 8, 14, 21, 5],
]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"a{k}" for k in range(6)])
    j = gp.Set(m, "j", records=[f"b{k}" for k in range(6)])
    c = gp.Parameter(
        m,
        "c",
        domain=[i, j],
        records=[(f"a{r}", f"b{k}", v) for r, row in enumerate(WEIGHTS) for k, v in enumerate(row)],
    )
    x = gp.Variable(m, "x", type="positive", domain=[i, j])
    left = gp.Equation(m, "left", domain=i)
    left[i] = gp.Sum(j, x[i, j]) == 1
    right = gp.Equation(m, "right", domain=j)
    right[j] = gp.Sum(i, x[i, j]) == 1
    matching = gp.Model(
        m, "matching", equations=[left, right], problem="LP", sense="MIN", objective=gp.Sum((i, j), c[i, j] * x[i, j])
    )
    matching.solve()
    assert matching.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": matching.objective_value,
        "integral": all(min(abs(v), abs(v - 1)) < 1e-9 for v in x.records["level"]),
    }


if __name__ == "__main__":
    print(solve())
