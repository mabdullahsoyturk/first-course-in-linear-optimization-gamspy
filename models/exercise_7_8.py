"""Cutting stock over all patterns, and with as few different patterns as possible (Exercise 7.8).

With all 29 patterns 1378 rolls suffice, one less than with the patterns found by column generation. A second integer
program minimizes the number of different patterns for at most R rolls, for R = 1378 and R = 1379.
"""

import gamspy as gp
from _patterns import DEMANDS, all_patterns


def solve():
    patterns = all_patterns()
    m = gp.Container()
    p = gp.Set(m, "p", records=range(len(patterns)), description="patterns")
    i = gp.Set(m, "i", records=range(len(DEMANDS)), description="widths")
    a = gp.Parameter(
        m, "a", domain=[i, p], records=[(r, k, v) for k, col in enumerate(patterns) for r, v in enumerate(col)]
    )
    d = gp.Parameter(m, "d", domain=i, records=list(enumerate(DEMANDS)))
    most = gp.Parameter(m, "most", domain=p, description="rolls that pattern p can use at most")
    most[p] = gp.Smax(i.where[a[i, p]], gp.math.ceil(d[i] / a[i, p]))
    limit = gp.Parameter(m, "limit", description="available rolls")

    x = gp.Variable(m, "x", type="integer", domain=p, description="rolls cut with pattern p")
    x.up[p] = most[p]
    used = gp.Variable(m, "used", type="binary", domain=p)
    demand = gp.Equation(m, "demand", domain=i)
    demand[i] = gp.Sum(p, a[i, p] * x[p]) >= d[i]
    rolls = gp.Equation(m, "rolls")
    rolls[...] = gp.Sum(p, x[p]) <= limit
    use = gp.Equation(m, "use", domain=p)
    use[p] = x[p] <= most[p] * used[p]

    exact = gp.Options(relative_optimality_gap=0, threads=2, time_limit=120)
    fewest_rolls = gp.Model(
        m, "fewest_rolls", equations=[demand], problem="MIP", sense="MIN", objective=gp.Sum(p, x[p])
    )
    fewest_rolls.solve(options=exact)
    assert fewest_rolls.status == gp.ModelStatus.OptimalGlobal
    relaxed = gp.Model(m, "relaxed", equations=[demand], problem="RMIP", sense="MIN", objective=gp.Sum(p, x[p]))
    relaxed.solve()
    assert relaxed.status == gp.ModelStatus.OptimalGlobal
    fewest_patterns = gp.Model(
        m, "fewest_patterns", equations=[demand, rolls, use], problem="MIP", sense="MIN", objective=gp.Sum(p, used[p])
    )
    kinds = {}
    for available in (1378, 1379):
        limit[...] = available
        fewest_patterns.solve(options=exact)
        assert fewest_patterns.status == gp.ModelStatus.OptimalGlobal
        kinds[str(available)] = fewest_patterns.objective_value
    return {
        "patterns": len(patterns),
        "objective": fewest_rolls.objective_value,
        "relaxation": relaxed.objective_value,
        "fewest_patterns": kinds,
    }


if __name__ == "__main__":
    print(solve())
