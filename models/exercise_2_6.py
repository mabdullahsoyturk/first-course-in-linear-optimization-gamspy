"""Multi-period investment that maximizes the cash after the last period (Exercise 2.6), with made-up data.

income[k, a] is the income of vehicle k in the a-th period of holding it, counted from the period of the investment,
with the returned principal included; the income of a period is available at the start of the next one.
"""

import gamspy as gp

PERIODS = 8
INFLOW = [100, 20, 20, 50, 0, 10, 0, 30]
INTEREST = 0.01
INCOME = {  # income in the 1st, 2nd, ... period of the investment
    "bond": [0.03, 0.03, 0.03, 1.03],
    "savings": [0.0, 1.05],
    "project": [0.0, 0.0, 0.0, 0.0, 1.28],
    "annuity": [0.36, 0.36, 0.36],
}


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(1, PERIODS + 1), description="periods")
    s = gp.Alias(m, "s", alias_with=t)
    k = gp.Set(m, "k", records=list(INCOME), description="investment vehicles")
    p = gp.Parameter(m, "p", domain=t, records=[(n + 1, v) for n, v in enumerate(INFLOW)])
    v = gp.Parameter(
        m,
        "v",
        domain=[k, s, t],
        records=[
            (name, a, a + n, value)
            for name, row in INCOME.items()
            for a in range(1, PERIODS + 1)
            for n, value in enumerate(row)
            if a + n <= PERIODS
        ],
        description="income in period t per dollar invested in period s",
    )

    x = gp.Variable(m, "x", type="positive", domain=[k, t], description="invested at the start of period t")
    cash = gp.Variable(m, "cash", type="positive", domain=t, description="cash held during period t")
    available = gp.Equation(m, "available", domain=t)
    available[t] = gp.Sum(k, x[k, t]) + cash[t] == p[t] + (1 + INTEREST) * cash[t.lag(1)] + gp.Sum(
        (k, s), v[k, s, t.lag(1)] * x[k, s]
    )
    last = str(PERIODS)
    invest = gp.Model(
        m,
        "invest",
        equations=[available],
        problem="LP",
        sense="MAX",
        objective=(1 + INTEREST) * cash[last] + gp.Sum((k, s), v[k, s, last] * x[k, s]),
    )
    invest.solve()
    assert invest.status == gp.ModelStatus.OptimalGlobal
    return {"objective": invest.objective_value}


if __name__ == "__main__":
    print(solve())
