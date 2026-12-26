"""Degeneracy and kinks of the optimal value function (Exercise 6.7).

f(b) = min -x1 over the system of Exercise 3.4 equals -min(b1, b2). At b = (1, 1) the one-sided slopes in b1 are the
two dual solutions (-1, 0) and (0, -1), found as the range of y1 over the optimal dual solutions.
"""

import gamspy as gp

A = [[1, 1, 1, 0], [1, 0, 0, 1]]
RIGHT_HAND_SIDES = [(1, 1), (0.5, 1), (1.5, 1), (1, 0.25), (3, 2), (0, 4)]


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=range(1, 5))
    i = gp.Set(m, "i", records=range(1, 3))
    a = gp.Parameter(m, "a", domain=[i, j], records=[(r + 1, k + 1, A[r][k]) for r in range(2) for k in range(4)])
    b = gp.Parameter(m, "b", domain=i)
    c = gp.Parameter(m, "c", domain=j, records=[(1, -1)])
    x = gp.Variable(m, "x", type="positive", domain=j)
    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = gp.Sum(j, a[i, j] * x[j]) == b[i]
    lp = gp.Model(m, "lp", equations=[balance], problem="LP", sense="MIN", objective=gp.Sum(j, c[j] * x[j]))
    values = []
    for rhs in RIGHT_HAND_SIDES:
        b.setRecords([(1, rhs[0]), (2, rhs[1])])
        lp.solve()
        assert lp.status == gp.ModelStatus.OptimalGlobal
        values.append(lp.objective_value)

    b.setRecords([(1, 1), (2, 1)])
    y = gp.Variable(m, "y", domain=i)
    dual = gp.Equation(m, "dual", domain=j)
    dual[j] = gp.Sum(i, y[i] * a[i, j]) <= c[j]
    optimal = gp.Equation(m, "optimal")
    optimal[...] = gp.Sum(i, y[i] * b[i]) == values[0]
    slopes = []
    for sense in ("MIN", "MAX"):
        model = gp.Model(m, f"y1_{sense}", equations=[dual, optimal], problem="LP", sense=sense, objective=1 * y["1"])
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        slopes.append([y.toDict()["1"], y.toDict()["2"]])
    return {"values": values, "dual_solutions": slopes}


if __name__ == "__main__":
    print(solve())
