"""Modeling a disjunction of two intervals with the smallest and with larger big-M values (Example 8.15).

-12 <= x <= 2 (y = 0) or 5 <= x <= 20 (y = 1). For each choice of M1 and M2 the point of the disjunction that is
closest to 3.8 is found, and the feasible values of the relaxed y at x = 3.5 show how loose the relaxation is.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    m1 = gp.Parameter(m, "m1")
    m2 = gp.Parameter(m, "m2")
    x = gp.Variable(m, "x")
    x.lo = -12
    x.up = 20
    y = gp.Variable(m, "y", type="binary")
    distance = gp.Variable(m, "distance", type="positive")
    upper = gp.Equation(m, "upper")
    upper[...] = x <= 2 + m1 * y
    lower = gp.Equation(m, "lower")
    lower[...] = x + m2 * (1 - y) >= 5
    left = gp.Equation(m, "left")
    left[...] = distance >= 3.8 - x
    right = gp.Equation(m, "right")
    right[...] = distance >= x - 3.8
    closest = gp.Model(
        m, "closest", equations=[upper, lower, left, right], problem="MIP", sense="MIN", objective=distance
    )
    ends = [
        gp.Model(m, f"y_{sense}", equations=[upper, lower], problem="RMIP", sense=sense, objective=y)
        for sense in ("MIN", "MAX")
    ]
    out = {}
    for name, (v1, v2) in {"tight": (18, 17), "loose": (25, 25)}.items():
        m1[...] = v1
        m2[...] = v2
        x.lo = -12
        x.up = 20
        closest.solve(options=gp.Options(relative_optimality_gap=0))
        assert closest.status == gp.ModelStatus.OptimalGlobal
        nearest = x.toValue()
        x.fx = 3.5
        y_range = []
        for model in ends:
            model.solve()
            assert model.status == gp.ModelStatus.OptimalGlobal
            y_range.append(model.objective_value)
        out[name] = {"objective": closest.objective_value, "x": nearest, "relaxed_y_at_3.5": y_range}
    return out


if __name__ == "__main__":
    print(solve())
