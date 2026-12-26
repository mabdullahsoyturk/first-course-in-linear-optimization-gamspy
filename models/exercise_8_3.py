"""Comparing three formulations of the vertex packings of a small graph (Exercise 8.3).

The solution set of S_i lies in that of S_j when the largest left-hand side of every inequality of S_j over S_i does
not exceed its right-hand side, which takes one LP per inequality.
"""

import gamspy as gp

SYSTEMS = {  # rows (coefficients, right-hand side); x >= 0 holds in all systems
    "S1": [((2, 2, 1, 1), 2), ((1, 0, 0, 0), 1), ((0, 1, 0, 0), 1), ((0, 0, 1, 0), 1), ((0, 0, 0, 1), 1)],
    "S2": [((1, 1, 1, 0), 1), ((1, 1, 0, 1), 1)],
    "S3": [((1, 1, 0, 0), 1), ((1, 0, 1, 0), 1), ((1, 0, 0, 1), 1), ((0, 1, 1, 0), 1), ((0, 1, 0, 1), 1)],
}


def solve():
    m = gp.Container()
    r = gp.Set(m, "r", records=range(1, 6), description="rows")
    j = gp.Set(m, "j", records=range(1, 5))
    s = gp.Set(m, "s", records=list(SYSTEMS), description="formulations")
    row = gp.Set(m, "row", domain=[s, r], records=[(k, n + 1) for k, rows in SYSTEMS.items() for n in range(len(rows))])
    a = gp.Parameter(
        m,
        "a",
        domain=[s, r, j],
        records=[
            (k, n + 1, q + 1, v)
            for k, rows in SYSTEMS.items()
            for n, (co, _) in enumerate(rows)
            for q, v in enumerate(co)
        ],
    )
    b = gp.Parameter(
        m,
        "b",
        domain=[s, r],
        records=[(k, n + 1, rhs) for k, rows in SYSTEMS.items() for n, (_, rhs) in enumerate(rows)],
    )
    current = gp.Set(m, "current", domain=s)
    c = gp.Parameter(m, "c", domain=j)

    x = gp.Variable(m, "x", type="positive", domain=j)
    formulation = gp.Equation(m, "formulation", domain=[s, r])
    formulation[row[s, r]].where[current[s]] = gp.Sum(j, a[s, r, j] * x[j]) <= b[s, r]
    lp = gp.Model(m, "lp", equations=[formulation], problem="LP", sense="MAX", objective=gp.Sum(j, c[j] * x[j]))
    largest = {}
    for inner in SYSTEMS:
        current.setRecords([inner])
        for outer in SYSTEMS:
            if inner == outer:
                continue
            values = []
            for coefficients, _ in SYSTEMS[outer]:
                c.setRecords([(q + 1, v) for q, v in enumerate(coefficients)])
                lp.solve()
                assert lp.status == gp.ModelStatus.OptimalGlobal
                values.append(lp.objective_value)
            largest[f"{inner} in {outer}"] = values
    contained = {
        key: all(v <= rhs + 1e-9 for v, (_, rhs) in zip(values, SYSTEMS[key.split()[-1]]))
        for key, values in largest.items()
    }
    return {"largest_lhs": largest, "contained": contained}


if __name__ == "__main__":
    print(solve())
