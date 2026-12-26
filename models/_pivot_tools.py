"""Pivot and Gomory tools for a standard-form LP, after pivot_tools.ipynb (Appendix A.5 of the book).

    (P)  min c'x,  Ax = b, x >= 0        (D)  max y'b,  y'A <= c'

The notebook inverts the basis matrix with sympy. Here a single GAMSPy model does that work: with the nonbasic
variables fixed at zero and the basic ones free, its solution is the basic solution of the basis, the marginals of the
equations are the dual basic solution and the marginals of the fixed variables are the reduced costs. Solving the same
model with one nonbasic variable fixed at one gives the edge direction, and solving it for the right-hand side e_i
gives column i of the basis inverse, from which the Gomory cuts are built. A cut on (D) is a new column of (P).
"""

import math
from fractions import Fraction

import gamspy as gp
import numpy as np

TOL = 1e-9


def snap(value):
    """Replace a float by the rational number with a small denominator that it represents, if there is one."""
    near = float(Fraction(value).limit_denominator(100000))
    return near if abs(near - value) < TOL else value


def is_integer(value):
    return abs(value - round(value)) < 1e-7


class PivotTools:
    def __init__(self, A, b, c, beta, extra_columns=0):
        A = np.array(A, dtype=float)
        self.m, self.n = A.shape
        size = self.n + extra_columns
        self.beta = list(beta)
        self.eta = [j for j in range(self.n) if j not in self.beta]

        m = self.container = gp.Container()
        i = gp.Set(m, "i", records=range(self.m))
        j = gp.Set(m, "j", records=range(size))
        self._nonbasic = gp.Set(m, "nonbasic", domain=j)
        self._a = gp.Parameter(m, "a", domain=[i, j])
        self._b = gp.Parameter(m, "b", domain=i)
        self._c = gp.Parameter(m, "c", domain=j)
        self._level = gp.Parameter(m, "level", domain=j, description="values of the nonbasic variables")
        self._x = x = gp.Variable(m, "x", domain=j)
        self._balance = gp.Equation(m, "balance", domain=i)
        self._balance[i] = gp.Sum(j, self._a[i, j] * x[j]) == self._b[i]
        self._j = j
        self._basis = gp.Model(
            m,
            "basis",
            equations=[self._balance],
            problem="LP",
            sense="MIN",
            objective=gp.Sum(j, self._c[j] * x[j]),
        )
        self.A = np.zeros((self.m, size))
        self.A[:, : self.n] = A
        self.c = np.zeros(size)
        self.c[: self.n] = c
        self.b = np.array(b, dtype=float)
        self.b_true = self.b.copy()
        self._size = size

    def _solve(self, rhs, entering=None):
        """Solve the equations for the current basis; `entering` is a nonbasic variable that is fixed at one."""
        self._a.setRecords(self.A)
        self._c.setRecords(self.c)
        self._b.setRecords(np.array(rhs, dtype=float))
        self._nonbasic.setRecords([j for j in range(self._size) if j not in self.beta])
        self._level.setRecords([] if entering is None else [(entering, 1)])
        x, j = self._x, self._j
        x.lo[j] = -gp.SpecialValues.POSINF
        x.up[j] = gp.SpecialValues.POSINF
        x.fx[j].where[self._nonbasic[j]] = self._level[j]
        self._basis.solve()
        assert self._basis.status == gp.ModelStatus.OptimalGlobal, "the columns do not form a basis"
        level = x.records["level"].to_numpy()[: self.n]
        return np.array([snap(v) for v in level])

    def algebra(self):
        """Basic solution, dual basic solution, reduced costs and objective value of the current basis."""
        self.xbar = self._solve(self.b)
        self.ybar = np.array([snap(v) for v in self._balance.records["marginal"]])
        self.cbar = np.array([snap(v) for v in self._x.records["marginal"][: self.n]])
        self.cbar[self.beta] = 0
        self.objval = self._basis.objective_value

    def ratios(self, entering):
        """Ratios of the basic variables when the nonbasic variable `entering` increases, and the direction zbar."""
        self.zbar = self._solve(self.b, entering) - self.xbar
        self.zbar[np.abs(self.zbar) < TOL] = 0
        return [self.xbar[k] / -self.zbar[k] if self.zbar[k] < 0 else math.inf for k in self.beta]

    def swap(self, entering, leaving):
        position = self.beta.index(leaving)
        self.eta[self.eta.index(entering)] = leaving
        self.beta[position] = entering

    def perturb(self, eps):
        """Perturb b to b + (eps, eps^2, ...)', numerically instead of symbolically."""
        self.b = self.b_true + eps ** np.arange(1, self.m + 1)

    def simplex(self, max_pivots=200, prefer=None):
        """Worry-free simplex algorithm from a feasible basis: most negative reduced cost, smallest ratio.

        Returns "optimal" or "unbounded" (then zbar is an improving ray). `prefer` leaves the basis first in a tie.
        """
        self.path = []
        for _ in range(max_pivots):
            self.algebra()
            assert self.xbar.min() > -1e-7, "the starting basis is not feasible"
            self.path.append((tuple(self.beta), self.objval))
            entering = min(self.eta, key=lambda j: self.cbar[j], default=None)
            if entering is None or self.cbar[entering] > -TOL:
                return "optimal"
            ratios = self.ratios(entering)
            best = min(ratios)
            if best == math.inf:
                return "unbounded"
            ties = [k for k, r in zip(self.beta, ratios) if r <= best + TOL]
            self.swap(entering, prefer if prefer in ties else ties[0])
        raise RuntimeError("pivot limit reached; the algorithm may be cycling")

    def append(self, column, cost):
        """Add a column to (P), that is, a constraint y'column <= cost to (D)."""
        self.A[:, self.n] = [snap(v) for v in column]
        self.c[self.n] = snap(cost)
        self.eta.append(self.n)
        self.n += 1

    def _source(self, i):
        """Right-hand side g and value v = ybar'g to cut on: variable i of (D), or the objective for i = "obj"."""
        g = np.array(self.b_true if i == "obj" else np.eye(self.m)[i], dtype=float)
        v = snap(float(self.ybar @ g))
        assert not is_integer(v), "the value is an integer, there is no cut"
        return g, v, self._solve(g)[self.beta]

    def pure_gomory(self, i):
        g, _, h = self._source(i)
        r = -np.array([math.floor(v + TOL) for v in h])
        column = g + self.A[:, self.beta] @ r
        self.append(column, math.floor(float(self.ybar @ column) + TOL))

    def mixed_gomory(self, i, shift=None):
        """Gomory mixed-integer cut; `shift` is the integer vector t of Exercise 8.12 (zero for the plain cut)."""
        g, v, h = self._source(i)
        f = v - math.floor(v)
        if shift is not None:
            t = np.array(shift(h, f), dtype=float)
            g = g + self.A[:, self.beta] @ t
            h = h + t
            v = snap(float(self.ybar @ g))
        r = np.maximum(0, -h)
        self.append(self.A[:, self.beta] @ r - (f - 1) * g, self.c[self.beta] @ r - (f - 1) * math.floor(v + TOL))

    def strengthened_gomory(self, i):
        """Mixed-integer cut strengthened by the integrality of all variables (Exercise 8.12)."""

        def shift(h, f):
            fractions = [v - math.floor(v + TOL) for v in h]
            return [-math.floor(v + TOL) if fk <= f + TOL else -math.ceil(v - TOL) for v, fk in zip(h, fractions)]

        self.mixed_gomory(i, shift)

    def cuts(self, start):
        """Columns appended after the first `start` ones, as [entries of the column..., right-hand side]."""
        return [[*self.A[:, j].tolist(), float(self.c[j])] for j in range(start, self.n)]
