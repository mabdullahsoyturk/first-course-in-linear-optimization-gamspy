"""Big-M models of the disjunction of two polytopes, after Disjunctive.ipynb (Appendix A.14).

An inequality beta - alpha'x >= 0 is a row [beta, -alpha']. The variable y is 1 for x in P and 0 for x in Q.
"""

import gamspy as gp

EXAMPLES = {
    "d=2": {
        "P": [[-1, 1, 0], [-1, 0, 1], [7, -3, -1]],
        "Q": [[-4, 1, 1], [5, -2, 1], [2, 1, -2], [-3, 0, 2]],
    },
    "d=3": {
        "P": [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, -1, -1, -1]],
        "Q": [[5, -1, 0, 0], [5, 0, -1, 0], [5, 0, 0, -1], [-14, 1, 1, 1]],
    },
}
HULLS = {  # inequalities beta - alpha'x + gamma y >= 0 of the convex hull C, printed by the notebook
    "d=2": [
        [-3, 0, 2, 1],
        [1, 0, 0, -1],
        [-2, 1, 0, 1],
        [-4, 1, 1, 2],
        [2, 1, -2, 5],
        [15, -3, -1, -8],
        [5, -2, 1, -2],
        [0, 0, 0, 1],
    ],
    "d=3": [
        [-9, 0, 1, 1, 9],
        [-14, 1, 1, 1, 14],
        [-4, 0, 0, 1, 4],
        [-9, 1, 0, 1, 9],
        [1, 0, 0, 0, -1],
        [-4, 1, 0, 0, 4],
        [-9, 1, 1, 0, 9],
        [-4, 0, 1, 0, 4],
        [10, 0, -1, -1, -9],
        [15, -1, -1, -1, -14],
        [5, 0, 0, -1, -4],
        [10, -1, 0, -1, -9],
        [5, 0, -1, 0, -4],
        [10, -1, -1, 0, -9],
        [0, 0, 0, 0, 1],
        [5, -1, 0, 0, -4],
    ],
}


class Minimizer:
    """min g0 + g'z over the solutions of rows [beta, -alpha'] in the free variables z."""

    def __init__(self, rows):
        n = len(rows[0]) - 1
        m = self.m = gp.Container()
        r = gp.Set(m, "r", records=range(len(rows)))
        k = gp.Set(m, "k", records=[f"z{q}" for q in range(1, n + 1)])
        a = gp.Parameter(
            m,
            "a",
            domain=[r, k],
            records=[(p, f"z{q}", v) for p, row in enumerate(rows) for q, v in enumerate(row) if q],
        )
        beta = gp.Parameter(m, "beta", domain=r, records=[(p, row[0]) for p, row in enumerate(rows)])
        self.g = gp.Parameter(m, "g", domain=k)
        self.g0 = gp.Parameter(m, "g0")
        self.z = gp.Variable(m, "z", domain=k)
        inside = gp.Equation(m, "inside", domain=r)
        inside[r] = beta[r] + gp.Sum(k, a[r, k] * self.z[k]) >= 0
        self.lp = gp.Model(
            m,
            "minimize",
            equations=[inside],
            problem="LP",
            sense="MIN",
            objective=self.g0 + gp.Sum(k, self.g[k] * self.z[k]),
        )

    def __call__(self, row):
        self.g0.setRecords(float(row[0]))
        self.g.setRecords([(f"z{q}", v) for q, v in enumerate(row) if q])
        self.lp.solve()
        assert self.lp.status == gp.ModelStatus.OptimalGlobal
        return self.lp.objective_value


def smallest_big_m(rows, other):
    """For each row beta - alpha'x >= 0 the least M with beta - alpha'x + M >= 0 on the other polytope."""
    minimum = Minimizer(other)
    return [-minimum(row) for row in rows]


def big_m_model(P, Q, MP, MQ):
    """Rows of the big-M model in (x, y), with 0 <= y <= 1."""
    d = len(P[0]) - 1
    rows = [[row[0] + M, *row[1:], -M] for row, M in zip(P, MP)]
    rows += [[*row, M] for row, M in zip(Q, MQ)]
    return rows + [[1, *[0] * d, -1], [0, *[0] * d, 1]]
