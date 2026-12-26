"""Two integer programs whose LP relaxations are misleading (Examples 8.16 and 8.17)."""

import gamspy as gp


def guarded_point(k):
    """max y2 with 2k y1 + y2 <= 2k, -2k y1 + y2 <= 0."""
    m = gp.Container()
    y1 = gp.Variable(m, "y1", type="integer")
    y2 = gp.Variable(m, "y2", type="integer")
    for y in (y1, y2):
        y.lo = -gp.SpecialValues.POSINF
        y.up = gp.SpecialValues.POSINF
    falling = gp.Equation(m, "falling", definition=2 * k * y1 + y2 <= 2 * k)
    rising = gp.Equation(m, "rising", definition=-2 * k * y1 + y2 <= 0)
    return [
        gp.Model(m, f"m{p}", equations=[falling, rising], problem=p, sense="MAX", objective=y2) for p in ("MIP", "RMIP")
    ]


def pairs(size):
    """max sum y with y_i + y_l <= 1 for all pairs."""
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, size + 1))
    other = gp.Alias(m, "other", alias_with=i)
    y = gp.Variable(m, "y", type="integer", domain=i)
    pair = gp.Equation(m, "pair", domain=[i, i])
    pair[i, other].where[gp.Ord(i) < gp.Ord(other)] = y[i] + y[other] <= 1
    return [
        gp.Model(m, f"m{p}", equations=[pair], problem=p, sense="MAX", objective=gp.Sum(i, y[i]))
        for p in ("MIP", "RMIP")
    ]


def solve():
    out = {}
    for name, models in {"example_8_16": guarded_point(50), "example_8_17": pairs(15)}.items():
        values = []
        for model in models:
            model.solve(options=gp.Options(relative_optimality_gap=0, threads=2))
            assert model.status == gp.ModelStatus.OptimalGlobal
            values.append(model.objective_value)
        out[name] = {"integer": values[0], "relaxation": values[1]}
    return out


if __name__ == "__main__":
    print(solve())
