"""Matrix-style LP with inequality and equality blocks, and its dual solution (MatrixLP.ipynb).

The random instance of the notebook (seed 56) is stored in data/matrix_lp.json.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "matrix_lp.json"


def solve():
    data = {key: np.array(value) for key, value in json.loads(DATA.read_text()).items()}
    (m1, n1), n2, m2 = data["A"].shape, data["B"].shape[1], data["D"].shape[0]

    m = gp.Container()
    i = gp.Set(m, "i", records=range(m1), description="inequalities")
    k = gp.Set(m, "k", records=range(m2), description="equations")
    p = gp.Set(m, "p", records=range(n1), description="nonnegative variables")
    q = gp.Set(m, "q", records=range(n2), description="nonpositive variables")
    a = gp.Parameter(m, "a", domain=[i, p], records=data["A"])
    bw = gp.Parameter(m, "bw", domain=[i, q], records=data["B"])
    d = gp.Parameter(m, "d", domain=[k, p], records=data["D"])
    b = gp.Parameter(m, "b", domain=i, records=data["b"])
    g = gp.Parameter(m, "g", domain=k, records=data["g"])
    c = gp.Parameter(m, "c", domain=p, records=data["c"])
    f = gp.Parameter(m, "f", domain=q, records=data["f"])

    x = gp.Variable(m, "x", type="positive", domain=p)
    w = gp.Variable(m, "w", type="negative", domain=q)
    inequality = gp.Equation(m, "ineq", domain=i)
    inequality[i] = gp.Sum(p, a[i, p] * x[p]) + gp.Sum(q, bw[i, q] * w[q]) <= b[i]
    equality = gp.Equation(m, "equality", domain=k)
    equality[k] = gp.Sum(p, d[k, p] * x[p]) == g[k]
    lp = gp.Model(
        m,
        "matrix_lp",
        equations=[inequality, equality],
        problem="LP",
        sense="MIN",
        objective=gp.Sum(p, c[p] * x[p]) + gp.Sum(q, f[q] * w[q]),
    )
    lp.solve()
    assert lp.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": lp.objective_value,
        "x": list(x.records["level"]),
        "w": list(w.records["level"]),
        "y": list(inequality.records["marginal"]),
        "v": list(equality.records["marginal"]),
    }


if __name__ == "__main__":
    print(solve())
