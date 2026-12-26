"""Production planning LP with duals, slacks and sensitivity ranges (Production.ipynb, Section 2.1).

The notebook reads the ranges in which the optimal basis stays optimal from Gurobi attributes. Here every end of a
range is a small LP, which is also what Exercise 6.1 asks for: the nonbasic variables stay at zero and the change of
one right-hand side (or, in the dual, of one objective coefficient) is made as small and as large as possible.
"""

import gamspy as gp

A = [[8, 5], [8, 6], [8, 7]]
B = [32, 33, 35]
C = [3, 2]
LIMIT = 1e6  # a change that reaches this bound is reported as infinite


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(3), description="resources")
    j = gp.Set(m, "j", records=range(2), description="activities")
    a = gp.Parameter(m, "a", domain=[i, j], records=[(r, k, A[r][k]) for r in range(3) for k in range(2)])
    b = gp.Parameter(m, "b", domain=i, records=list(enumerate(B)))
    c = gp.Parameter(m, "c", domain=j, records=list(enumerate(C)))

    x = gp.Variable(m, "x", type="positive", domain=j)
    resource = gp.Equation(m, "resource", domain=i)
    resource[i] = gp.Sum(j, a[i, j] * x[j]) <= b[i]
    production = gp.Model(
        m, "production", equations=[resource], problem="LP", sense="MAX", objective=gp.Sum(j, c[j] * x[j])
    )
    production.solve()
    assert production.status == gp.ModelStatus.OptimalGlobal
    result = {
        "objective": production.objective_value,
        "x": [x.toDict()[str(k)] for k in range(2)],
        "dual_slack": list(x.records["marginal"]),
        "y": list(resource.records["marginal"]),
        "slack": [u - v for u, v in zip(B, resource.records["level"])],
    }

    # partition of the variables and of the slacks; the optimum is not degenerate
    basic_x = gp.Set(m, "basic_x", domain=j)
    basic_s = gp.Set(m, "basic_s", domain=i)
    basic_x[j] = x.l[j] > 1e-9
    basic_s[i] = b[i] - resource.l[i] > 1e-9

    # right-hand side ranging: A x + s = b + delta e_i with the same basis
    changed_i = gp.Set(m, "changed_i", domain=i)
    xr = gp.Variable(m, "xr", type="positive", domain=j)
    s = gp.Variable(m, "s", type="positive", domain=i)
    delta = gp.Variable(m, "delta")
    delta.lo = -LIMIT
    delta.up = LIMIT
    keep_primal = gp.Equation(m, "keep_primal", domain=i)
    keep_primal[i] = (
        gp.Sum(basic_x[j], a[i, j] * xr[j]) + s[i].where[basic_s[i]] == b[i] + gp.Number(1).where[changed_i[i]] * delta
    )
    # objective ranging: y'A - t = c + delta e_j with the same basis
    changed_j = gp.Set(m, "changed_j", domain=j)
    y = gp.Variable(m, "y", type="positive", domain=i)
    t = gp.Variable(m, "t", type="positive", domain=j)
    keep_dual = gp.Equation(m, "keep_dual", domain=j)
    keep_dual[j] = (
        gp.Sum(i.where[~basic_s[i]], a[i, j] * y[i]) - t[j].where[~basic_x[j]]
        == c[j] + gp.Number(1).where[changed_j[j]] * delta
    )

    def ranges(name, equation, changed, elements):
        models = [
            gp.Model(m, f"{name}_{sense.lower()}", equations=[equation], problem="LP", sense=sense, objective=delta)
            for sense in ("MIN", "MAX")
        ]
        out = []
        for element in elements:
            changed.setRecords([element])
            ends = []
            for model in models:
                model.solve()
                assert model.status == gp.ModelStatus.OptimalGlobal
                value = model.objective_value
                ends.append(value if abs(value) < LIMIT / 2 else float("inf") * value)
            out.append(ends)
        return out

    result["rhs_range"] = ranges("rhs", keep_primal, changed_i, ["0", "1", "2"])
    result["cost_range"] = ranges("cost", keep_dual, changed_j, ["0", "1"])
    return result


if __name__ == "__main__":
    print(solve())
