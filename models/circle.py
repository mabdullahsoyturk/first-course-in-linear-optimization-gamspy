"""Hoffman's circle: the cone behind a cycling simplex algorithm (Circle.ipynb, Section 6.1.3).

The notebook draws the ten triangles spanned by the origin and consecutive points of a closed curve of ten points. In
the column geometry of the book the points are the columns of min c'x, Ax = 0, x >= 0 with the third coordinate as cost.
Here the LP is solved: nonnegative multipliers that sum to at most one keep it bounded, so the optimal value zero
shows that no point of the cone lies below the origin and that x = 0 is optimal.
"""

import math

import gamspy as gp


def points():
    t = 2 * math.pi / 5
    c, s = math.cos(t), math.sin(t)
    rotation = [[c, -s, 0], [s, c, 0], [(c - 1) / c, s / c, 1]]
    x, y = [1, 0, 0], [0, 0.5 * math.tan(t / 2), 0]
    out = []
    for _ in range(5):
        out += [x, y]
        x, y = ([sum(r * v for r, v in zip(row, p)) for row in rotation] for p in (x, y))
    return out


def solve():
    columns = points()
    m = gp.Container()
    j = gp.Set(m, "j", records=range(10), description="points of the curve")
    i = gp.Set(m, "i", records=["a1", "a2"])
    a = gp.Parameter(
        m, "a", domain=[i, j], records=[(f"a{r + 1}", n, p[r]) for n, p in enumerate(columns) for r in range(2)]
    )
    c = gp.Parameter(m, "c", domain=j, records=[(n, p[2]) for n, p in enumerate(columns)])
    x = gp.Variable(m, "x", type="positive", domain=j)
    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = gp.Sum(j, a[i, j] * x[j]) == 0
    normalization = gp.Equation(m, "normalization")
    normalization[...] = gp.Sum(j, x[j]) <= 1
    lp = gp.Model(
        m, "circle", equations=[balance, normalization], problem="LP", sense="MIN", objective=gp.Sum(j, c[j] * x[j])
    )
    lp.solve()
    assert lp.status == gp.ModelStatus.OptimalGlobal
    return {"objective": lp.objective_value, "points": columns}


if __name__ == "__main__":
    print(solve())
