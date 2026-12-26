"""Dantzig-Wolfe decomposition in two phases (Decomp.ipynb, Section 7.1).

min c'x, Ex >= h, Ax = b, x >= 0 with Ex >= h as complicating constraints. The main LP collects basic feasible
solutions and rays of {Ax = b, x >= 0}; columns are never deleted. The notebook takes a ray from Gurobi when the
subproblem is unbounded; here it comes from a second LP over the rays scaled to sum to one. The instance of the
notebook (seed 25) is stored in data/decomp.json. The number of iterations depends on the solver.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "decomp.json"
MAXIT = 600


def solve():
    data = {key: np.array(value) for key, value in json.loads(DATA.read_text()).items()}
    E, A, h, b, c = (data[key] for key in "EAhbc")
    m1, n = E.shape

    m = gp.Container()
    k = gp.Set(m, "k", records=range(MAXIT), description="generated columns")
    i = gp.Set(m, "i", records=range(m1), description="complicating constraints")
    r = gp.Set(m, "r", records=range(len(b)), description="easy constraints")
    j = gp.Set(m, "j", records=range(n))
    ep = gp.Parameter(m, "ep", domain=[i, j], records=E)
    ap = gp.Parameter(m, "ap", domain=[r, j], records=A)
    hp = gp.Parameter(m, "hp", domain=i, records=h)
    bp = gp.Parameter(m, "bp", domain=r, records=b)
    cp = gp.Parameter(m, "cp", domain=j, records=c)

    # the problem as one LP
    x = gp.Variable(m, "x", type="positive", domain=j)
    complicating = gp.Equation(m, "complicating", domain=i)
    complicating[i] = gp.Sum(j, ep[i, j] * x[j]) >= hp[i]
    easy = gp.Equation(m, "easy", domain=r)
    easy[r] = gp.Sum(j, ap[r, j] * x[j]) == bp[r]
    full = gp.Model(
        m, "full", equations=[complicating, easy], problem="LP", sense="MIN", objective=gp.Sum(j, cp[j] * x[j])
    )
    full.solve()
    assert full.status == gp.ModelStatus.OptimalGlobal
    lp_value = full.objective_value

    # subproblem, and the LP that finds a ray when the subproblem is unbounded
    price = gp.Parameter(m, "price", domain=j, records=np.zeros(n))
    sub = gp.Model(m, "sub", equations=[easy], problem="LP", sense="MIN", objective=gp.Sum(j, price[j] * x[j]))
    z = gp.Variable(m, "z", type="positive", domain=j)
    direction = gp.Equation(m, "direction", domain=r)
    direction[r] = gp.Sum(j, ap[r, j] * z[j]) == 0
    scale = gp.Equation(m, "scale")
    scale[...] = gp.Sum(j, z[j]) == 1
    ray = gp.Model(
        m, "ray", equations=[direction, scale], problem="LP", sense="MIN", objective=gp.Sum(j, price[j] * z[j])
    )

    # main LP, with an artificial variable in phase one
    col = gp.Set(m, "col", domain=k, description="columns generated so far")
    point = gp.Set(m, "point", domain=k, description="columns that are basic feasible solutions")
    ex = gp.Parameter(m, "ex", domain=[i, k])
    cost = gp.Parameter(m, "cost", domain=k)
    phase_one = gp.Parameter(m, "phase_one", records=1)
    weight = gp.Variable(m, "weight", type="positive", domain=k)
    artificial = gp.Variable(m, "artificial", type="positive")
    linking = gp.Equation(m, "linking", domain=i)
    linking[i] = gp.Sum(col[k], ex[i, k] * weight[k]) + artificial.where[phase_one] >= hp[i]
    convexity = gp.Equation(m, "convexity")
    convexity[...] = gp.Sum(point[k], weight[k]) == 1
    main = gp.Model(
        m,
        "main",
        equations=[linking, convexity],
        problem="LP",
        sense="MIN",
        objective=artificial.where[phase_one] + gp.Sum(col[k], cost[k] * weight[k]).where[~phase_one],
    )

    sub.freeze(modifiables=[price])
    ray.freeze(modifiables=[price])
    columns = []

    def add(vector, is_point):
        name = str(len(columns))
        columns.append(vector)
        ex[i, name] = gp.Parameter(m, "new", domain=i, records=E @ vector)[i]
        cost[name] = float(c @ vector)
        col[name] = True
        if is_point:
            point[name] = True

    def levels(variable):
        return variable.records["level"].to_numpy()

    sub.solve()
    assert sub.status == gp.ModelStatus.OptimalGlobal
    add(levels(x), True)
    first_feasible = None
    for _ in range(MAXIT):
        main.solve()
        assert main.status == gp.ModelStatus.OptimalGlobal
        if phase_one.toValue() and main.objective_value < 1e-7:
            phase_one[...] = 0
            main.solve()
            assert main.status == gp.ModelStatus.OptimalGlobal
            first_feasible = main.objective_value
        y = linking.records["marginal"].to_numpy()
        sigma = convexity.records["marginal"].item()
        price.setRecords((0 if first_feasible is None else c) - y @ E)
        sub.solve()
        if sub.status == gp.ModelStatus.OptimalGlobal:
            if sub.objective_value - sigma > -1e-4:
                break
            add(levels(x), True)
        else:
            ray.solve()
            assert ray.status == gp.ModelStatus.OptimalGlobal and ray.objective_value < 0
            add(levels(z), False)
    else:
        raise RuntimeError("iteration limit")
    assert first_feasible is not None, "phase one did not find a feasible solution"
    solution = np.column_stack(columns) @ levels(weight)[: len(columns)]
    return {
        "objective": main.objective_value,
        "lp_value": lp_value,
        "recovered": float(c @ solution),
        "violation": float(max(0, (h - E @ solution).max(), np.abs(A @ solution - b).max())),
        "columns": len(columns),
    }


if __name__ == "__main__":
    print(solve())
