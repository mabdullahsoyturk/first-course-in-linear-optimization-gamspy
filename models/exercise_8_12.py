"""Pure, mixed-integer and strengthened mixed-integer Gomory cuts on Example 8.24 (Exercise 8.12 f).

The three cuts on y0 for the first basis are listed as [coefficients..., right-hand side]. Then the example is solved
with strengthened cuts on the first fractional variable.
"""

from _pivot_tools import PivotTools, is_integer

A = [[7, 8, -1, 1, 3], [5, 6, -1, 2, 1]]
B = [26, 19]
C = [126, 141, -10, 5, 67]


def solve():
    first = {}
    for kind in ("pure", "mixed", "strengthened"):
        lp = PivotTools(A, B, C, beta=[0, 1], extra_columns=1)
        lp.algebra()
        getattr(lp, f"{kind}_gomory")(0)
        first[kind] = lp.cuts(5)[0]

    lp = PivotTools(A, B, C, beta=[0, 1], extra_columns=20)
    bounds = []
    while True:
        assert lp.simplex() == "optimal"
        bounds.append(lp.objval)
        fractional = [i for i in range(lp.m) if not is_integer(lp.ybar[i])]
        if not fractional:
            break
        lp.strengthened_gomory(fractional[0])
    return {"objective": lp.objval, "y": lp.ybar.tolist(), "first_cuts": first, "bounds": bounds}


if __name__ == "__main__":
    print(solve())
