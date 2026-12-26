"""Gomory cutting planes for a pure-integer problem in dual form (pure_gomory_example_1.ipynb, Example 8.24).

As in the notebook, the first round cuts on y1 and the second round on both y0 and y1.
"""

from _pivot_tools import PivotTools

A = [[7, 8, -1, 1, 3], [5, 6, -1, 2, 1]]
B = [26, 19]
C = [126, 141, -10, 5, 67]


def solve():
    lp = PivotTools(A, B, C, beta=[0, 1], extra_columns=3)
    values = []
    solutions = []
    for rows in ([1], [0, 1], []):
        assert lp.simplex() == "optimal"
        values.append(lp.objval)
        solutions.append(lp.ybar.tolist())
        for i in rows:
            lp.pure_gomory(i)
    return {"objective": lp.objval, "y": solutions[-1], "bounds": values, "solutions": solutions, "cuts": lp.cuts(5)}


if __name__ == "__main__":
    print(solve())
