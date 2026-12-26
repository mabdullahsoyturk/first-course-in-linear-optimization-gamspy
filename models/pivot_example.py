"""Simplex pivots from a given basis to the optimal one (pivot_example.ipynb, Examples 3.1, 4.4 and 4.8)."""

from _pivot_tools import PivotTools

A = [[1, 2, 1, 0, 0, 0], [3, 1, 0, 1, 0, 0], [1.5, 1.5, 0, 0, 1, 0], [0, 1, 0, 0, 0, 1]]
B = [7, 9, 6, 3.3]
C = [6, 7, -2, 0, 4, 4.5]


def solve():
    lp = PivotTools(A, B, C, beta=[0, 1, 3, 5])
    assert lp.simplex() == "optimal"
    return {
        "objective": lp.objval,
        "bases": [list(basis) for basis, _ in lp.path],
        "objectives": [value for _, value in lp.path],
        "x": lp.xbar.tolist(),
        "y": lp.ybar.tolist(),
        "reduced_costs": lp.cbar.tolist(),
    }


if __name__ == "__main__":
    print(solve())
