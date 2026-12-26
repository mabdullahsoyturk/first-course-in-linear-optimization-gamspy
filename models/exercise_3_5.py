"""Every extreme point is the unique optimum of some objective (Exercises 3.4 and 3.5 c).

For each extreme point of the degenerate system of Exercise 3.4 the cost vector is zero on the positive variables and
one elsewhere. The extreme point is optimal with value zero; it is unique because the largest and the smallest value
of every variable over the optimal solutions agree.
"""

import gamspy as gp

A = [[1, 1, 1, 0], [1, 0, 0, 1]]
B = [1, 1]
EXTREME_POINTS = [(1, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 1)]


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=range(1, 5))
    i = gp.Set(m, "i", records=range(1, 3))
    a = gp.Parameter(m, "a", domain=[i, j], records=[(r + 1, k + 1, A[r][k]) for r in range(2) for k in range(4)])
    b = gp.Parameter(m, "b", domain=i, records=[(r + 1, v) for r, v in enumerate(B)])
    c = gp.Parameter(m, "c", domain=j)
    d = gp.Parameter(m, "d", domain=j, description="second objective")
    x = gp.Variable(m, "x", type="positive", domain=j)
    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = gp.Sum(j, a[i, j] * x[j]) == b[i]
    optimal_face = gp.Equation(m, "optimal_face")
    optimal_face[...] = gp.Sum(j, c[j] * x[j]) <= 0
    lp = gp.Model(m, "lp", equations=[balance], problem="LP", sense="MIN", objective=gp.Sum(j, c[j] * x[j]))
    spread = gp.Model(
        m, "spread", equations=[balance, optimal_face], problem="LP", sense="MIN", objective=gp.Sum(j, d[j] * x[j])
    )
    out = []
    for point in EXTREME_POINTS:
        c.setRecords([(k + 1, 0 if v > 0 else 1) for k, v in enumerate(point)])
        lp.solve()
        assert lp.status == gp.ModelStatus.OptimalGlobal
        ranges = []
        for k in range(4):
            ends = []
            for sign in (1, -1):
                d.setRecords([(k + 1, sign)])
                spread.solve()
                assert spread.status == gp.ModelStatus.OptimalGlobal
                ends.append(sign * spread.objective_value)
            ranges.append(ends)
        out.append({"objective": lp.objective_value, "min": [r[0] for r in ranges], "max": [r[1] for r in ranges]})
    return {"points": out}


if __name__ == "__main__":
    print(solve())
