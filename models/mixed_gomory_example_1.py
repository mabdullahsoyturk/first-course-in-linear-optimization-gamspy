"""Gomory mixed-integer cuts, only y1 must be integer (mixed_gomory_example_1.ipynb, Example 8.33)."""

from _pivot_tools import PivotTools, is_integer

A = [[5, 2, 10, -6], [-9, -1, 8, 12]]
B = [4, 3]
C = [106, 7, 62, 11]


def solve():
    lp = PivotTools(A, B, C, beta=[1, 2], extra_columns=5)
    solutions = []
    while True:
        assert lp.simplex() == "optimal"
        solutions.append(lp.ybar.tolist())
        if is_integer(lp.ybar[1]):
            break
        lp.mixed_gomory(1)
    return {"objective": lp.objval, "y": solutions[-1], "solutions": solutions, "cuts": lp.cuts(4)}


if __name__ == "__main__":
    print(solve())
