"""Staffing with shifts of consecutive periods (Section 8.1.1), with made-up data.

The matrix has consecutive ones in every column, so the LP has an integer optimal solution.
"""

import gamspy as gp

REQUIRED = [3, 5, 8, 9, 9, 7, 8, 10, 6, 4]
SHIFTS = [(s, s + length) for length in (3, 4, 6) for s in range(len(REQUIRED) - length + 1)]
COST = {3: 34, 4: 41, 6: 55}


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=range(len(SHIFTS)), description="shifts")
    i = gp.Set(m, "i", records=range(len(REQUIRED)), description="periods")
    covers = gp.Set(
        m, "covers", domain=[j, i], records=[(k, t) for k, (a, b) in enumerate(SHIFTS) for t in range(a, b)]
    )
    b = gp.Parameter(m, "b", domain=i, records=list(enumerate(REQUIRED)))
    c = gp.Parameter(m, "c", domain=j, records=[(k, COST[e - s]) for k, (s, e) in enumerate(SHIFTS)])
    x = gp.Variable(m, "x", type="positive", domain=j, description="workers on shift j")
    staff = gp.Equation(m, "staff", domain=i)
    staff[i] = gp.Sum(covers[j, i], x[j]) >= b[i]
    staffing = gp.Model(m, "staffing", equations=[staff], problem="LP", sense="MIN", objective=gp.Sum(j, c[j] * x[j]))
    staffing.solve()
    assert staffing.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": staffing.objective_value,
        "integral": all(abs(v - round(v)) < 1e-9 for v in x.records["level"]),
    }


if __name__ == "__main__":
    print(solve())
