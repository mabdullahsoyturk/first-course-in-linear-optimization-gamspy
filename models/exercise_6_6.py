"""Ranging the objective coefficients of the pivot example (Exercise 6.6 c).

The change of one cost is made as small and as large as possible while the optimal basis stays dual feasible, that is,
while its dual solution and reduced costs satisfy y'A + r = c + delta e_j with r = 0 on the basis and r >= 0.
"""

import gamspy as gp

A = [[1, 2, 1, 0, 0, 0], [3, 1, 0, 1, 0, 0], [1.5, 1.5, 0, 0, 1, 0], [0, 1, 0, 0, 0, 1]]
B = [7, 9, 6, 3.3]
C = [6, 7, -2, 0, 4, 4.5]
LIMIT = 1e6  # a change that reaches this bound is reported as infinite


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=range(6))
    i = gp.Set(m, "i", records=range(4))
    a = gp.Parameter(m, "a", domain=[i, j], records=[(r, k, A[r][k]) for r in range(4) for k in range(6)])
    b = gp.Parameter(m, "b", domain=i, records=list(enumerate(B)))
    c = gp.Parameter(m, "c", domain=j, records=list(enumerate(C)))
    x = gp.Variable(m, "x", type="positive", domain=j)
    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = gp.Sum(j, a[i, j] * x[j]) == b[i]
    lp = gp.Model(m, "lp", equations=[balance], problem="LP", sense="MIN", objective=gp.Sum(j, c[j] * x[j]))
    lp.solve()
    assert lp.status == gp.ModelStatus.OptimalGlobal
    objective = lp.objective_value

    basic = gp.Set(m, "basic", domain=j)
    basic[j] = x.l[j] > 1e-9
    changed = gp.Set(m, "changed", domain=j)
    y = gp.Variable(m, "y", domain=i)
    reduced = gp.Variable(m, "reduced", type="positive", domain=j)
    delta = gp.Variable(m, "delta")
    delta.lo = -LIMIT
    delta.up = LIMIT
    keep = gp.Equation(m, "keep", domain=j)
    keep[j] = gp.Sum(i, y[i] * a[i, j]) + reduced[j].where[~basic[j]] == c[j] + gp.Number(1).where[changed[j]] * delta
    ends = [
        gp.Model(m, f"end_{sense.lower()}", equations=[keep], problem="LP", sense=sense, objective=delta)
        for sense in ("MIN", "MAX")
    ]
    ranges = []
    for k in range(6):
        changed.setRecords([k])
        row = []
        for model in ends:
            model.solve()
            assert model.status == gp.ModelStatus.OptimalGlobal
            value = model.objective_value
            row.append(value if abs(value) < LIMIT / 2 else float("inf") * value)
        ranges.append(row)
    return {"objective": objective, "cost_range": ranges}


if __name__ == "__main__":
    print(solve())
