"""Piecewise-linear approximation with an adjacency condition (Section 8.2.3), two formulations (Exercise 8.5).

Made-up example: minimize f(x) + 0.4 |x - 6| for f(x) = 3 sin(x) + x / 2, 1 <= x <= 10, with 21 breakpoints on [0, 10].
The second objective also charges 1.5 for every interval that starts between 3 and 9. Both formulations have the same
MIP values, but the relaxation of the original one is weaker: it halves the charge by activating a free interval.
"""

import math

import gamspy as gp

BREAKPOINTS = [k / 2 for k in range(21)]


def f(x):
    return 3 * math.sin(x) + x / 2


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=range(1, len(BREAKPOINTS) + 1), description="breakpoints")
    q = gp.Alias(m, "q", alias_with=j)
    interval = gp.Set(m, "interval", domain=j)
    interval[j] = gp.Ord(j) < gp.Card(j)
    xi = gp.Parameter(m, "xi", domain=j, records=[(k + 1, v) for k, v in enumerate(BREAKPOINTS)])
    fx = gp.Parameter(m, "fx", domain=j, records=[(k + 1, f(v)) for k, v in enumerate(BREAKPOINTS)])
    cost = gp.Parameter(m, "cost", domain=j, description="cost of activating an interval")

    lam = gp.Variable(m, "lam", type="positive", domain=j)
    y = gp.Variable(m, "y", type="binary", domain=j)
    distance = gp.Variable(m, "distance", type="positive", description="|x - 6|")
    x = gp.Sum(j, lam[j] * xi[j])
    weights = gp.Equation(m, "weights")
    weights[...] = gp.Sum(j, lam[j]) == 1
    one = gp.Equation(m, "one")
    one[...] = gp.Sum(interval[j], y[j]) == 1
    left = gp.Equation(m, "left")
    left[...] = distance >= 6 - x
    right = gp.Equation(m, "right")
    right[...] = distance >= x - 6
    domain = gp.Equation(m, "x_domain")
    domain[...] = x >= 1
    # original formulation: lambda_j <= y_{j-1} + y_j
    adjacent = gp.Equation(m, "adjacent", domain=j)
    adjacent[j] = lam[j] <= y[j.lag(1)].where[interval[j.lag(1)]] + y[j].where[interval[j]]
    # alternative formulation with cumulative sums
    cumulative_up = gp.Equation(m, "cumulative_up", domain=j)
    cumulative_up[j].where[gp.Ord(j) <= gp.Card(j) - 2] = gp.Sum(q.where[gp.Ord(q) <= gp.Ord(j)], y[q]) <= gp.Sum(
        q.where[gp.Ord(q) <= gp.Ord(j) + 1], lam[q]
    )
    cumulative_down = gp.Equation(m, "cumulative_down", domain=j)
    cumulative_down[j].where[(gp.Ord(j) >= 2) & interval[j]] = gp.Sum(
        q.where[(gp.Ord(q) >= gp.Ord(j)) & interval[q]], y[q]
    ) <= gp.Sum(q.where[gp.Ord(q) >= gp.Ord(j)], lam[q])

    common = [weights, one, left, right, domain]
    formulations = {"original": [adjacent], "alternative": [cumulative_up, cumulative_down]}
    value = gp.Sum(j, fx[j] * lam[j]) + 0.4 * distance + gp.Sum(interval[j], cost[j] * y[j])
    out = {}
    for name, rows in formulations.items():
        for problem in ("MIP", "RMIP"):
            model = gp.Model(
                m, f"{name}_{problem.lower()}", equations=common + rows, problem=problem, sense="MIN", objective=value
            )
            values = []
            for with_cost in (False, True):
                cost[j] = (1.5 if with_cost else 0) * gp.Number(1).where[(xi[j] >= 3) & (xi[j] <= 9)]
                model.solve(options=gp.Options(relative_optimality_gap=0, threads=2))
                assert model.status == gp.ModelStatus.OptimalGlobal
                values.append(model.objective_value)
            out[f"{name}_{problem.lower()}"] = values
    return {"objective": out["original_mip"][0], **out}


if __name__ == "__main__":
    print(solve())
