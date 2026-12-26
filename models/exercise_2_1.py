"""Dual of the production problem: cheapest resource prices that make every activity unprofitable (Exercise 2.1)."""

import gamspy as gp

A = [[8, 5], [8, 6], [8, 7]]
B = [32, 33, 35]
C = [3, 2]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(3), description="resources")
    j = gp.Set(m, "j", records=range(2), description="activities")
    a = gp.Parameter(m, "a", domain=[i, j], records=[(r, k, A[r][k]) for r in range(3) for k in range(2)])
    b = gp.Parameter(m, "b", domain=i, records=list(enumerate(B)))
    c = gp.Parameter(m, "c", domain=j, records=list(enumerate(C)))

    y = gp.Variable(m, "y", type="positive", domain=i, description="price per unit of resource")
    unprofitable = gp.Equation(m, "unprofitable", domain=j)
    unprofitable[j] = gp.Sum(i, y[i] * a[i, j]) >= c[j]
    pricing = gp.Model(
        m, "pricing", equations=[unprofitable], problem="LP", sense="MIN", objective=gp.Sum(i, y[i] * b[i])
    )
    pricing.solve()
    assert pricing.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": pricing.objective_value,
        "y": list(y.records["level"]),
        "x": list(unprofitable.records["marginal"]),
    }


if __name__ == "__main__":
    print(solve())
