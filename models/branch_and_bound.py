"""Branch and bound with GAMSPy solving the relaxations (Section 8.4), on Examples 8.24 and 8.33.

Diving, down branch first. The subproblems differ only in the bounds of the integer variables.
"""

import math

import gamspy as gp

EXAMPLES = {
    "example_8_24": ([[7, 8, -1, 1, 3], [5, 6, -1, 2, 1]], [26, 19], [126, 141, -10, 5, 67], [0, 1]),
    "example_8_33": ([[5, 2, 10, -6], [-9, -1, 8, 12]], [4, 3], [106, 7, 62, 11], [1]),
}
INF = math.inf


def branch_and_bound(A, b, c, integers):
    m = gp.Container()
    j = gp.Set(m, "j", records=range(len(c)))
    i = gp.Set(m, "i", records=range(len(b)))
    a = gp.Parameter(m, "a", domain=[i, j], records=[(r, k, v) for r, row in enumerate(A) for k, v in enumerate(row)])
    bp = gp.Parameter(m, "bp", domain=i, records=list(enumerate(b)))
    cp = gp.Parameter(m, "cp", domain=j, records=list(enumerate(c)))
    y = gp.Variable(m, "y", domain=i)
    rows = gp.Equation(m, "rows", domain=j)
    rows[j] = gp.Sum(i, y[i] * a[i, j]) <= cp[j]
    relaxation = gp.Model(m, "relax", equations=[rows], problem="LP", sense="MAX", objective=gp.Sum(i, y[i] * bp[i]))

    best, incumbent, nodes = -INF, None, 0
    todo = [{i: (-INF, INF) for i in integers}]
    while todo:
        node = todo.pop()
        nodes += 1
        for k, (low, high) in node.items():
            y.lo[str(k)] = low
            y.up[str(k)] = high
        relaxation.solve()
        if relaxation.status != gp.ModelStatus.OptimalGlobal or relaxation.objective_value <= best + 1e-9:
            continue
        level = y.records["level"].tolist()
        fractional = [k for k in integers if abs(level[k] - round(level[k])) > 1e-7]
        if not fractional:
            best, incumbent = relaxation.objective_value, level
            continue
        k = fractional[0]
        low, high = node[k]
        todo.append(node | {k: (math.ceil(level[k]), high)})
        todo.append(node | {k: (low, math.floor(level[k]))})
    return {"objective": best, "y": incumbent, "nodes": nodes}


def solve():
    return {name: branch_and_bound(*data) for name, data in EXAMPLES.items()}


if __name__ == "__main__":
    print(solve())
