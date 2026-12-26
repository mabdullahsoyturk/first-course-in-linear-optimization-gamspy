"""Inequalities for products of binary variables: the Boolean quadric polytope (BQP.ipynb, Exercise 8.7).

The notebook computes all inequalities of BQP_n = conv{(x, y): x binary, y_ij = x_i x_j} with cddlib. That is not an
optimization problem, so the inequality classes it prints (with switching) are taken as data here. Renaming and
switching indices generates all 4, 16, 56 and 368 inequalities for n = 2, ..., 5. The models check them: an integer
program with the four inequalities per product shows that each class is valid and tight, its LP relaxation shows which
classes are new, and for an indefinite quadratic objective the LP over all inequalities has the binary optimum as value.
"""

from itertools import combinations, permutations

import gamspy as gp

# class: number of indices, coefficients of x, coefficients of y_12, y_13, ..., right-hand side
CLASSES = [
    (2, (0, 0), (-1,), 0),
    (3, (1, 1, 1), (-1, -1, -1), 1),
    (4, (2, 2, 2, 2), (-1,) * 6, 3),
    (5, (5, 3, 3, 3, 3), (-2, -2, -2, -2) + (-1,) * 6, 6),
    (5, (3,) * 5, (-1,) * 10, 6),
    (5, (2,) * 5, (-1,) * 10, 3),
]
QUADRATIC = {(1, 2): 5, (1, 3): -4, (1, 4): 3, (1, 5): -6, (2, 3): 4, (2, 4): -5, (2, 5): 2, (3, 4): 6, (3, 5): -3}
QUADRATIC |= {(4, 5): 4}
LINEAR = {1: 1, 2: -2, 3: -1, 4: -2, 5: 1}


def orbit(row, n):
    """All inequalities obtained from (coefficients of x, {pair: coefficient of y}, rhs) by renaming and switching."""
    index = range(1, n + 1)

    def key(a, b, c):
        return tuple(a[i] for i in index), tuple(b[p] for p in combinations(index, 2)), c

    def unpack(k):
        return dict(zip(index, k[0])), dict(zip(combinations(index, 2), k[1])), k[2]

    seen = {key(*row)}
    todo = list(seen)
    while todo:
        a, b, c = unpack(todo.pop())
        new = []
        for s in permutations(index):
            to = dict(zip(index, s))
            new.append(({to[i]: a[i] for i in index}, {tuple(sorted((to[i], to[j]))): v for (i, j), v in b.items()}, c))
        for k in index:  # x_k -> 1 - x_k, y_kj -> x_j - y_kj
            a2, b2 = dict(a), dict(b)
            a2[k] = -a[k]
            for (i, j), v in b.items():
                if k in (i, j):
                    a2[j if i == k else i] += v
                    b2[i, j] = -v
            new.append((a2, b2, c - a[k]))
        for candidate in map(lambda r: key(*r), new):
            if candidate not in seen:
                seen.add(candidate)
                todo.append(candidate)
    return seen


def padded(cls, n):
    size, a, b, c = cls
    x = {i: a[i - 1] if i <= size else 0 for i in range(1, n + 1)}
    inner = dict(zip(combinations(range(1, size + 1), 2), b))
    return x, {p: inner.get(p, 0) for p in combinations(range(1, n + 1), 2)}, c


def solve():
    m = gp.Container()
    r = gp.Set(m, "r", records=range(1, 369), description="inequalities")
    i = gp.Set(m, "i", records=range(1, 6))
    j = gp.Alias(m, "j", alias_with=i)
    pair = gp.Set(m, "pair", domain=[i, i], records=list(combinations(range(1, 6), 2)))
    cx = gp.Parameter(m, "cx", domain=i)
    cy = gp.Parameter(m, "cy", domain=[i, i])
    x = gp.Variable(m, "x", type="binary", domain=i)
    y = gp.Variable(m, "y", type="positive", domain=[i, i])
    value = gp.Sum(i, cx[i] * x[i]) + gp.Sum(pair[i, j], cy[i, j] * y[i, j])

    first = gp.Equation(m, "first", domain=[i, i])
    first[pair[i, j]] = y[i, j] <= x[i]
    second = gp.Equation(m, "second", domain=[i, i])
    second[pair[i, j]] = y[i, j] <= x[j]
    both = gp.Equation(m, "both", domain=[i, i])
    both[pair[i, j]] = x[i] + x[j] - y[i, j] <= 1
    basic = [first, second, both]

    def maximize(problem, equations, a, b):
        cx.setRecords(list(a.items()))
        cy.setRecords([(*p, v) for p, v in b.items()])
        model = gp.Model(
            m, f"max_{problem.lower()}", equations=equations, problem=problem, sense="MAX", objective=value
        )
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=2))
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    rows = [padded(cls, 5) for cls in CLASSES]
    tight = [maximize("MIP", basic, a, b) for a, b, _ in rows]
    relaxed = [maximize("RMIP", basic, a, b) for a, b, _ in rows]

    counts = {n: sum(len(orbit(padded(cls, n), n)) for cls in CLASSES if cls[0] <= n) for n in (2, 3, 4, 5)}
    inequalities = sorted(set().union(*(orbit(row, 5) for row in rows)))
    ax = gp.Parameter(
        m,
        "ax",
        domain=[r, i],
        records=[(k + 1, q + 1, v) for k, h in enumerate(inequalities) for q, v in enumerate(h[0])],
    )
    ay = gp.Parameter(
        m,
        "ay",
        domain=[r, i, i],
        records=[
            (k + 1, *p, v) for k, h in enumerate(inequalities) for p, v in zip(combinations(range(1, 6), 2), h[1])
        ],
    )
    rhs = gp.Parameter(m, "rhs", domain=r, records=[(k + 1, h[2]) for k, h in enumerate(inequalities)])
    hull = gp.Equation(m, "hull", domain=r)
    hull[r] = gp.Sum(i, ax[r, i] * x[i]) + gp.Sum(pair[i, j], ay[r, i, j] * y[i, j]) <= rhs[r]
    return {
        "inequalities": {str(n): v for n, v in counts.items()},
        "class_maximum": tight,
        "class_maximum_relaxed": relaxed,
        "quadratic_binary": maximize("MIP", basic, LINEAR, QUADRATIC),
        "quadratic_basic_lp": maximize("RMIP", basic, LINEAR, QUADRATIC),
        "quadratic_hull_lp": maximize("RMIP", [hull], LINEAR, QUADRATIC),
    }


if __name__ == "__main__":
    print(solve())
