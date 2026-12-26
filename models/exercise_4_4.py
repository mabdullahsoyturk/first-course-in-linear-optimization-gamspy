"""A cycle of the worry-free simplex algorithm on Hoffman's circle (Exercise 4.4).

Every pivot of the cycle is checked: the entering variable has a negative reduced cost and the leaving variable a
positive entry in the entering column. All 2k pivots are degenerate, so the objective value stays at zero.
"""

from _circle import circle, cycle
from _pivot_tools import PivotTools


def solve():
    out = {}
    for k in (5, 6, 7):
        a, b, c = circle(k)
        bases = cycle(k)
        lp = PivotTools(a, b, c, beta=bases[0])
        reduced_costs, pivots, values = [], [], []
        for old, new in zip(bases, bases[1:]):
            entering = next(j for j in new if j not in old)
            leaving = next(j for j in old if j not in new)
            lp.algebra()
            lp.ratios(entering)
            reduced_costs.append(float(lp.cbar[entering]))
            pivots.append(float(-lp.zbar[leaving]))
            values.append(lp.objval)
            lp.swap(entering, leaving)
        assert sorted(lp.beta) == sorted(bases[0])
        out[f"k={k}"] = {
            "pivots": len(pivots),
            "legal": max(reduced_costs) < 0 < min(pivots),
            "reduced_costs": reduced_costs,
            "pivot_elements": pivots,
            "objective": max(abs(v) for v in values),
        }
    return out


if __name__ == "__main__":
    print(solve())
