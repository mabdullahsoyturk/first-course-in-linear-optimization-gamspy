"""Optimal value as a function of one right-hand side (Exercise 6.2), for the production problem.

The amount b0 of the first resource varies. The value is concave and piecewise linear because the problem is a
maximization; the marginal of the resource constraint is the slope.
"""

import gamspy as gp

A = [[8, 5], [8, 6], [8, 7]]
B = [32, 33, 35]
C = [3, 2]
GRID = [0, 10, 20, 25, 28, 30, 31, 32, 32.5, 33, 34, 40]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(3))
    j = gp.Set(m, "j", records=range(2))
    a = gp.Parameter(m, "a", domain=[i, j], records=[(r, k, A[r][k]) for r in range(3) for k in range(2)])
    b = gp.Parameter(m, "b", domain=i, records=list(enumerate(B)))
    c = gp.Parameter(m, "c", domain=j, records=list(enumerate(C)))
    x = gp.Variable(m, "x", type="positive", domain=j)
    resource = gp.Equation(m, "resource", domain=i)
    resource[i] = gp.Sum(j, a[i, j] * x[j]) <= b[i]
    lp = gp.Model(m, "lp", equations=[resource], problem="LP", sense="MAX", objective=gp.Sum(j, c[j] * x[j]))
    values = []
    for amount in GRID:
        b["0"] = amount
        lp.solve()
        assert lp.status == gp.ModelStatus.OptimalGlobal
        values.append(lp.objective_value)
    b["0"] = -1
    lp.solve()
    return {
        "values": values,
        "infeasible_below_zero": lp.status
        in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleLocal, gp.ModelStatus.InfeasibleNoSolution),
    }


if __name__ == "__main__":
    print(solve())
