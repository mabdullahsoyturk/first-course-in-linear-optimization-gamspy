"""Finite Gomory algorithm on Example 8.24, with pure and with mixed-integer cuts (Exercise 8.11, Section 8.5.3).

The right-hand side is perturbed by (eps, eps^2)' with the number eps = 0.005 instead of a symbol. Every round cuts on
the objective value if it is fractional and otherwise on the first fractional variable.
"""

from _pivot_tools import PivotTools, is_integer

A = [[7, 8, -1, 1, 3], [5, 6, -1, 2, 1]]
B = [26, 19]
C = [126, 141, -10, 5, 67]


def finite_gomory(kind):
    lp = PivotTools(A, B, C, beta=[0, 1], extra_columns=20)
    lp.perturb(0.005)
    values, sources = [], []
    while True:
        assert lp.simplex() == "optimal"
        value = float(lp.ybar @ lp.b_true)
        values.append(value)
        if not is_integer(value):
            source = "obj"
        else:
            source = next((i for i in range(lp.m) if not is_integer(lp.ybar[i])), None)
        if source is None:
            return {"objective": value, "y": lp.ybar.tolist(), "bounds": values, "sources": sources, "cuts": lp.cuts(5)}
        sources.append(str(source))
        getattr(lp, f"{kind}_gomory")(source)


def solve():
    return {kind: finite_gomory(kind) for kind in ("pure", "mixed")}


if __name__ == "__main__":
    print(solve())
