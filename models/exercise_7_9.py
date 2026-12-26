"""Cutting stock by column generation when the machine has K blades (Exercise 7.9).

A pattern with scrap needs one cut per piece, a pattern without scrap one cut less. The knapsack subproblem gets a
binary variable for "no scrap" that raises the limit on the number of pieces from K to K + 1.
"""

import gamspy as gp
from _patterns import DEMANDS, ROLL, WIDTHS


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=range(100), description="possible patterns")
    known = gp.Set(m, "known", domain=p)
    i = gp.Set(m, "i", records=range(5), description="widths")
    w = gp.Parameter(m, "w", domain=i, records=list(enumerate(WIDTHS)))
    d = gp.Parameter(m, "d", domain=i, records=list(enumerate(DEMANDS)))
    a = gp.Parameter(m, "a", domain=[i, p])
    blades = gp.Parameter(m, "blades")

    x = gp.Variable(m, "x", type="positive", domain=p)
    demand = gp.Equation(m, "demand", domain=i)
    demand[i] = gp.Sum(known[p], a[i, p] * x[p]) >= d[i]
    master = gp.Model(m, "master", equations=[demand], problem="LP", sense="MIN", objective=gp.Sum(known[p], x[p]))

    pieces = gp.Variable(m, "pieces", type="integer", domain=i)
    full = gp.Variable(m, "full", type="binary", description="the pattern leaves no scrap")
    fits = gp.Equation(m, "fits")
    fits[...] = gp.Sum(i, w[i] * pieces[i]) <= ROLL
    no_scrap = gp.Equation(m, "no_scrap")
    no_scrap[...] = gp.Sum(i, w[i] * pieces[i]) >= ROLL * full
    cuts = gp.Equation(m, "cuts")
    cuts[...] = gp.Sum(i, pieces[i]) <= blades + full
    knapsack = gp.Model(
        m,
        "knapsack",
        equations=[fits, no_scrap, cuts],
        problem="MIP",
        sense="MAX",
        objective=gp.Sum(i, demand.m[i] * pieces[i]),
    )
    exact = gp.Options(relative_optimality_gap=0, threads=2)
    values = {}
    for k in (1, 2, 3):
        blades[...] = k
        known.setRecords(range(5))
        a.setRecords([(n, n, min(ROLL // width, k)) for n, width in enumerate(WIDTHS)])
        count = 5
        while True:
            master.solve()
            assert master.status == gp.ModelStatus.OptimalGlobal
            knapsack.solve(options=exact)
            assert knapsack.status == gp.ModelStatus.OptimalGlobal
            if knapsack.objective_value <= 1 + 1e-6:
                break
            a[i, str(count)] = gp.math.Round(pieces.l[i])
            known[str(count)] = True
            count += 1
        values[str(k)] = master.objective_value
    return {"rolls_lp": values}


if __name__ == "__main__":
    print(solve())
