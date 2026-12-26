"""A matrix-style LP, its dual, its standard form and the dual of the standard form (Exercise 1.7).

Uses the data of MatrixLP.ipynb. In the standard form x stays, w is replaced by -wm and s is the slack of the
inequalities. All four problems have the same optimal value.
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
    i = gp.Set(m, "i", records=range(m1))
    k = gp.Set(m, "k", records=range(m2))
    p = gp.Set(m, "p", records=range(n1))
    q = gp.Set(m, "q", records=range(n2))
    a = gp.Parameter(m, "a", domain=[i, p], records=data["A"])
    bw = gp.Parameter(m, "bw", domain=[i, q], records=data["B"])
    d = gp.Parameter(m, "d", domain=[k, p], records=data["D"])
    b = gp.Parameter(m, "b", domain=i, records=data["b"])
    g = gp.Parameter(m, "g", domain=k, records=data["g"])
    c = gp.Parameter(m, "c", domain=p, records=data["c"])
    f = gp.Parameter(m, "f", domain=q, records=data["f"])

    # the problem (P') of Exercise 1.6
    x = gp.Variable(m, "x", type="positive", domain=p)
    w = gp.Variable(m, "w", type="negative", domain=q)
    inequality = gp.Equation(m, "ineq", domain=i)
    inequality[i] = gp.Sum(p, a[i, p] * x[p]) + gp.Sum(q, bw[i, q] * w[q]) <= b[i]
    equality = gp.Equation(m, "equality", domain=k)
    equality[k] = gp.Sum(p, d[k, p] * x[p]) == g[k]
    primal_value = gp.Sum(p, c[p] * x[p]) + gp.Sum(q, f[q] * w[q])

    # its dual
    y = gp.Variable(m, "y", type="negative", domain=i)
    v = gp.Variable(m, "v", domain=k)
    dual_x = gp.Equation(m, "dual_x", domain=p)
    dual_x[p] = gp.Sum(i, y[i] * a[i, p]) + gp.Sum(k, v[k] * d[k, p]) <= c[p]
    dual_w = gp.Equation(m, "dual_w", domain=q)
    dual_w[q] = gp.Sum(i, y[i] * bw[i, q]) >= f[q]
    dual_value = gp.Sum(i, y[i] * b[i]) + gp.Sum(k, v[k] * g[k])

    # standard form: w = -wm, slack s
    wm = gp.Variable(m, "wm", type="positive", domain=q)
    s = gp.Variable(m, "s", type="positive", domain=i)
    standard_i = gp.Equation(m, "standard_i", domain=i)
    standard_i[i] = gp.Sum(p, a[i, p] * x[p]) - gp.Sum(q, bw[i, q] * wm[q]) + s[i] == b[i]
    standard_value = gp.Sum(p, c[p] * x[p]) - gp.Sum(q, f[q] * wm[q])

    # dual of the standard form: free multipliers, one <= constraint per column
    ys = gp.Variable(m, "ys", domain=i)
    col_x = gp.Equation(m, "col_x", domain=p)
    col_x[p] = gp.Sum(i, ys[i] * a[i, p]) + gp.Sum(k, v[k] * d[k, p]) <= c[p]
    col_w = gp.Equation(m, "col_w", domain=q)
    col_w[q] = -gp.Sum(i, ys[i] * bw[i, q]) <= -f[q]
    col_s = gp.Equation(m, "col_s", domain=i)
    col_s[i] = ys[i] <= 0
    standard_dual_value = gp.Sum(i, ys[i] * b[i]) + gp.Sum(k, v[k] * g[k])

    def optimum(name, equations, sense, objective):
        model = gp.Model(m, name, equations=equations, problem="LP", sense=sense, objective=objective)
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    return {
        "objective": optimum("primal", [inequality, equality], "MIN", primal_value),
        "dual": optimum("dual", [dual_x, dual_w], "MAX", dual_value),
        "standard": optimum("standard", [standard_i, equality], "MIN", standard_value),
        "standard_dual": optimum("standard_dual", [col_x, col_w, col_s], "MAX", standard_dual_value),
    }


if __name__ == "__main__":
    print(solve())
