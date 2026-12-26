"""Gomory cuts on an example where rounding is useless (pure_gomory_example_2.ipynb, Example 8.16, Exercise 8.9).

max y1 subject to 2k y0 + y1 <= 2k and -2k y0 + y1 <= 0 with integer y needs 2k rounds of cuts on y0.
"""

from _pivot_tools import PivotTools


def cutting_planes(k):
    lp = PivotTools([[2 * k, -2 * k], [1, 1]], [0, 1], [2 * k, 0], beta=[0, 1], extra_columns=2 * k + 1)
    path = []
    while True:
        assert lp.simplex() == "optimal"
        path.append(lp.ybar.tolist())
        if abs(lp.ybar[0] - round(lp.ybar[0])) < 1e-7:
            assert abs(lp.ybar[1] - round(lp.ybar[1])) < 1e-7
            return lp, path
        lp.pure_gomory(0)


def solve():
    lp, path = cutting_planes(3)
    return {
        "objective": lp.objval,
        "y": path[-1],
        "solutions": path,
        "rounds": {str(k): len(cutting_planes(k)[1]) - 1 for k in (1, 2, 3)},
    }


if __name__ == "__main__":
    print(solve())
