"""Cutting stock by column generation, then an integer program over the generated patterns (CSP.ipynb, Section 7.3).

The knapsack subproblem is solved as an integer program (the notebook can also use dynamic programming).
"""

import math

import gamspy as gp

ROLL = 110
WIDTHS = [70, 40, 55, 25, 35]
DEMANDS = [205, 2321, 143, 1089, 117]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(5), description="widths")
    p = gp.Set(m, "p", records=range(100), description="possible patterns")
    known = gp.Set(m, "known", domain=p, description="patterns generated so far")
    w = gp.Parameter(m, "w", domain=i, records=list(enumerate(WIDTHS)))
    d = gp.Parameter(m, "d", domain=i, records=list(enumerate(DEMANDS)))
    a = gp.Parameter(m, "a", domain=[i, p], description="pieces of width i in pattern p")

    # start with the elementary patterns
    known[p] = gp.Ord(p) <= gp.Card(i)
    a[i, p].where[gp.Ord(i) == gp.Ord(p)] = gp.math.floor(ROLL / w[i])

    x = gp.Variable(m, "x", type="positive", domain=p, description="rolls cut with pattern p")
    demand = gp.Equation(m, "demand", domain=i)
    demand[i] = gp.Sum(known[p], a[i, p] * x[p]) >= d[i]
    rolls = gp.Sum(known[p], x[p])
    master = gp.Model(m, "master", equations=[demand], problem="LP", sense="MIN", objective=rolls)

    pieces = gp.Variable(m, "pieces", type="integer", domain=i)
    fits = gp.Equation(m, "fits")
    fits[...] = gp.Sum(i, w[i] * pieces[i]) <= ROLL
    knapsack = gp.Model(
        m,
        "knapsack",
        equations=[fits],
        problem="MIP",
        sense="MAX",
        objective=gp.Sum(i, demand.m[i] * pieces[i]),
    )

    exact = gp.Options(relative_optimality_gap=0)
    values = []
    count = len(WIDTHS)
    while True:
        master.solve()
        assert master.status == gp.ModelStatus.OptimalGlobal
        values.append(master.objective_value)
        knapsack.solve(options=exact)
        assert knapsack.status == gp.ModelStatus.OptimalGlobal
        if 1 - knapsack.objective_value >= -1e-4:
            break
        a[i, str(count)] = gp.math.Round(pieces.l[i])
        known[str(count)] = True
        count += 1
    rounded_up = sum(math.ceil(v - 1e-9) for v in x.toDict().values())

    n = gp.Variable(m, "n", type="integer", domain=p)
    demand_int = gp.Equation(m, "demand_int", domain=i)
    demand_int[i] = gp.Sum(known[p], a[i, p] * n[p]) >= d[i]
    integer = gp.Model(
        m, "integer_master", equations=[demand_int], problem="MIP", sense="MIN", objective=gp.Sum(known[p], n[p])
    )
    integer.solve(options=exact)
    assert integer.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": values[-1],
        "lp_values": values,
        "patterns": count,
        "rounded_up": rounded_up,
        "integer_objective": integer.objective_value,
    }


if __name__ == "__main__":
    print(solve())
