"""Blending ingredients into products with limits on the fractions (Exercise 2.4), with made-up data."""

import gamspy as gp

AVAILABLE = {"wheat": 1000, "corn": 1500, "soy": 600, "salt": 100}
COST = {"wheat": 0.30, "corn": 0.20, "soy": 0.55, "salt": 0.10}
REQUIRED = {"poultry": 700, "cattle": 900, "horse": 300}
REVENUE = {"poultry": 0.62, "cattle": 0.48, "horse": 0.70}
FRACTIONS = {  # product: ingredient: (least, most)
    "poultry": {"wheat": (0.2, 0.6), "corn": (0.2, 0.5), "soy": (0.2, 0.4), "salt": (0.0, 0.02)},
    "cattle": {"wheat": (0.0, 0.3), "corn": (0.4, 0.8), "soy": (0.1, 0.3), "salt": (0.01, 0.05)},
    "horse": {"wheat": (0.4, 0.7), "corn": (0.1, 0.4), "soy": (0.1, 0.2), "salt": (0.01, 0.03)},
}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(AVAILABLE), description="ingredients")
    j = gp.Set(m, "j", records=list(REQUIRED), description="products")
    b = gp.Parameter(m, "b", domain=i, records=list(AVAILABLE.items()))
    c = gp.Parameter(m, "c", domain=i, records=list(COST.items()))
    d = gp.Parameter(m, "d", domain=j, records=list(REQUIRED.items()))
    e = gp.Parameter(m, "e", domain=j, records=list(REVENUE.items()))
    least = gp.Parameter(
        m, "least", domain=[i, j], records=[(r, p, lu[0]) for p, row in FRACTIONS.items() for r, lu in row.items()]
    )
    most = gp.Parameter(
        m, "most", domain=[i, j], records=[(r, p, lu[1]) for p, row in FRACTIONS.items() for r, lu in row.items()]
    )

    x = gp.Variable(m, "x", type="positive", domain=[i, j], description="kg of ingredient i in product j")
    y = gp.Variable(m, "y", type="positive", domain=j, description="kg of product j")
    y.lo[j] = d[j]
    available = gp.Equation(m, "available", domain=i)
    available[i] = gp.Sum(j, x[i, j]) <= b[i]
    mix = gp.Equation(m, "mix", domain=j)
    mix[j] = gp.Sum(i, x[i, j]) == y[j]
    at_least = gp.Equation(m, "at_least", domain=[i, j])
    at_least[i, j] = x[i, j] >= least[i, j] * y[j]
    at_most = gp.Equation(m, "at_most", domain=[i, j])
    at_most[i, j] = x[i, j] <= most[i, j] * y[j]
    blend = gp.Model(
        m,
        "blend",
        equations=[available, mix, at_least, at_most],
        problem="LP",
        sense="MAX",
        objective=gp.Sum(j, e[j] * y[j]) - gp.Sum((i, j), c[i] * x[i, j]),
    )
    blend.solve()
    assert blend.status == gp.ModelStatus.OptimalGlobal
    return {"objective": blend.objective_value, "production": y.toDict()}


if __name__ == "__main__":
    print(solve())
