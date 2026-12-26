"""Pure-integer programs in dual form solved with Gomory cuts (Exercise 8.10), small made-up examples.

max y'b, y'A <= c', y integer. The LP is re-solved with the simplex pivots of _pivot_tools.py; every round adds the
pure cut of the first fractional variable.
"""

from itertools import combinations

from _pivot_tools import PivotTools, is_integer

EXAMPLES = {  # A, b, c
    "knapsack": ([[3, -1, 0], [5, 0, -1]], [5, 8], [26, 0, 0]),
    "two_rows": ([[2, 1, -1, 0], [3, 4, 0, -1]], [3, 5], [13, 15, 0, 0]),
    "three_variables": (
        [[2, 1, 4, -1, 0, 0], [3, 5, 1, 0, -1, 0], [1, 2, 2, 0, 0, -1]],
        [4, 6, 3],
        [15, 22, 17, 0, 0, 0],
    ),
}


def feasible_basis(A, b):
    """Try the bases in lexicographic order; the examples are tiny."""
    for beta in combinations(range(len(A[0])), len(b)):
        lp = PivotTools(A, b, [0] * len(A[0]), beta)
        try:
            lp.algebra()
        except AssertionError:
            continue
        if min(lp.xbar) >= 0:
            return beta
    raise ValueError("no feasible basis")


def solve():
    out = {}
    for name, (A, b, c) in EXAMPLES.items():
        lp = PivotTools(A, b, c, feasible_basis(A, b), extra_columns=60)
        assert lp.simplex() == "optimal"
        relaxation = lp.objval
        rounds = 0
        while fractional := [i for i in range(lp.m) if not is_integer(lp.ybar[i])]:
            lp.pure_gomory(fractional[0])
            assert lp.simplex() == "optimal"
            rounds += 1
        out[name] = {"objective": lp.objval, "relaxation": relaxation, "rounds": rounds}
    return out


if __name__ == "__main__":
    print(solve())
