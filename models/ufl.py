"""Uncapacitated facility location with weak and strong forcing constraints (UFL.ipynb, Section 8.2.2).

The strong model is solved for the instance of the notebook (75 facilities, 4000 customers, seed 10, stored in
data/ufl.json). The weak model of that size takes too long, so both formulations and their LP relaxations are compared
on its first 10 facilities and 150 customers, the size the notebook suggests for the Gurobi trial license.
Exercise 8.4 asks for the comparison of the relaxations.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parent.parent / "data" / "ufl.json"


def facility_location(data, m_count, n_count, forcing, problem):
    m = gp.Container()
    j = gp.Set(m, "j", records=range(n_count), description="customers")
    i = gp.Set(m, "i", records=range(m_count), description="facilities")
    xy = gp.Set(m, "xy", records=["px", "py"])
    f = gp.Parameter(m, "f", domain=i, records=list(enumerate(data["f"][:m_count])))
    demand = gp.Parameter(m, "demand", domain=j, records=list(enumerate(data["demand"][:n_count])))
    at_i = gp.Parameter(
        m,
        "at_i",
        domain=[i, xy],
        records=[(k, q, data["f" + q.upper()[0] + q[1]][k]) for k in range(m_count) for q in ("px", "py")],
    )
    at_j = gp.Parameter(
        m,
        "at_j",
        domain=[j, xy],
        records=[(k, q, data["c" + q.upper()[0] + q[1]][k]) for k in range(n_count) for q in ("px", "py")],
    )
    c = gp.Parameter(m, "c", domain=[i, j], description="demand times distance")
    c[i, j] = demand[j] * gp.math.sqrt(gp.Sum(xy, gp.math.sqr(at_i[i, xy] - at_j[j, xy])))

    y = gp.Variable(m, "y", type="binary", domain=i, description="facility is open")
    x = gp.Variable(m, "x", type="positive", domain=[i, j], description="share of the demand of j served by i")
    serve = gp.Equation(m, "serve", domain=j)
    serve[j] = gp.Sum(i, x[i, j]) == 1
    if forcing == "strong":
        force = gp.Equation(m, "force", domain=[i, j])
        force[i, j] = x[i, j] <= y[i]
    else:
        force = gp.Equation(m, "force", domain=i)
        force[i] = gp.Sum(j, x[i, j]) <= gp.Card(j) * y[i]
    model = gp.Model(
        m,
        "ufl",
        equations=[serve, force],
        problem=problem,
        sense="MIN",
        objective=gp.Sum(i, f[i] * y[i]) + gp.Sum((i, j), c[i, j] * x[i, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=2, time_limit=300))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    data = json.loads(DATA.read_text())
    out = {"objective": facility_location(data, 75, 4000, "strong", "MIP")}
    for forcing in ("weak", "strong"):
        out[f"small_{forcing}"] = facility_location(data, 10, 150, forcing, "MIP")
        out[f"small_{forcing}_relaxation"] = facility_location(data, 10, 150, forcing, "RMIP")
    return out


if __name__ == "__main__":
    print(solve())
