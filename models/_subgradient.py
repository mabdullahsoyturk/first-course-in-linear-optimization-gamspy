"""Subgradient optimization for the Lagrangian dual, after SubgradProj.ipynb (Appendix A.8, Section 7.2).

(Q) min c'x, Ex >= h (or Ex = h), Ax = b, x >= 0. Relaxing the first block gives v(y) = y'h + min (c - E'y)'x over
Ax = b, x >= 0, and v is maximized over y (y >= 0 for inequalities). All LPs and the projections are GAMSPy models. When
the Lagrangian subproblem is unbounded, the ray for the feasibility cut comes from an LP over the rays scaled to sum to
one; the notebook takes it from Gurobi.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
OPTIMAL = (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)


class LagrangianDual:
    def __init__(self, instance, max_cuts=600):
        data = json.loads((DATA / f"{instance}.json").read_text())
        self.inequality = data["InequalityConstraint"]
        E, A, h, b, c = (np.array(data[key], dtype=float) for key in "EAhbc")
        self.E, self.h, self.c = E, h, c
        (d, n), r = E.shape, len(b)

        m = self.m = gp.Container()
        self.cut = cut = gp.Set(m, "cut", records=range(max_cuts), description="possible feasibility cuts")
        self.active = gp.Set(m, "active", domain=cut)
        j = gp.Set(m, "j", records=range(n))
        i = self.i = gp.Set(m, "i", records=range(d), description="relaxed constraints")
        k = gp.Set(m, "k", records=range(r), description="kept equations")
        ep = gp.Parameter(m, "ep", domain=[i, j], records=E)
        ap = gp.Parameter(m, "ap", domain=[k, j], records=A)
        hp = gp.Parameter(m, "hp", domain=i, records=h)
        bp = gp.Parameter(m, "bp", domain=k, records=b)
        cp = gp.Parameter(m, "cp", domain=j, records=c)

        self.x = x = gp.Variable(m, "x", type="positive", domain=j)
        kept = gp.Equation(m, "kept", domain=k)
        kept[k] = gp.Sum(j, ap[k, j] * x[j]) == bp[k]
        relaxed = gp.Equation(m, "relaxed", domain=i, type="geq" if self.inequality else "eq")
        lhs = gp.Sum(j, ep[i, j] * x[j])
        relaxed[i] = lhs >= hp[i] if self.inequality else lhs == hp[i]
        q = gp.Model(m, "q", equations=[kept, relaxed], problem="LP", sense="MIN", objective=gp.Sum(j, cp[j] * x[j]))
        q.solve()
        assert q.status == gp.ModelStatus.OptimalGlobal
        self.z = q.objective_value

        # starting multipliers for which the first subproblem is bounded
        self.y = y = gp.Variable(m, "y", type="positive" if self.inequality else "free", domain=i)
        pi = gp.Variable(m, "pi", domain=k)
        bounded_start = gp.Equation(m, "bounded_start", domain=j, description="E'y <= c")
        bounded_start[j] = gp.Sum(i, ep[i, j] * y[i]) <= cp[j]
        dual = gp.Equation(m, "dual", domain=j, description="constraints of the dual of Q")
        dual[j] = gp.Sum(k, ap[k, j] * pi[k]) + gp.Sum(i, ep[i, j] * y[i]) <= cp[j]
        self.start_best = gp.Model(
            m, "start_best", equations=[bounded_start], problem="LP", sense="MAX", objective=gp.Sum(i, hp[i] * y[i])
        )
        self.start_any = gp.Model(m, "start_any", equations=[dual], problem="LP", sense="FEASIBILITY")

        # Lagrangian subproblem and its rays
        self.price = price = gp.Parameter(m, "price", domain=j, records=c)
        self.sub = gp.Model(m, "sub", equations=[kept], problem="LP", sense="MIN", objective=gp.Sum(j, price[j] * x[j]))
        self.ray = ray = gp.Variable(m, "ray", type="positive", domain=j)
        direction = gp.Equation(m, "direction", domain=k)
        direction[k] = gp.Sum(j, ap[k, j] * ray[j]) == 0
        scale = gp.Equation(m, "scale")
        scale[...] = gp.Sum(j, ray[j]) == 1
        self.rays = gp.Model(
            m, "rays", equations=[direction, scale], problem="LP", sense="MIN", objective=gp.Sum(j, price[j] * ray[j])
        )

        # projection of a point onto the multipliers that satisfy the feasibility cuts
        self.point = point = gp.Parameter(m, "point", domain=i)
        self.lhs = gp.Parameter(m, "lhs", domain=[cut, i])
        self.rhs = gp.Parameter(m, "rhs", domain=cut)
        feasibility = gp.Equation(m, "feasibility", domain=cut)
        feasibility[self.active[cut]] = gp.Sum(i, self.lhs[cut, i] * y[i]) <= self.rhs[cut]
        self.projection = gp.Model(
            m,
            "projection",
            equations=[feasibility],
            problem="QCP",
            sense="MIN",
            objective=gp.Sum(i, gp.math.sqr(y[i] - point[i])),
        )
        self.frozen = False

    def smart_start(self):
        for model in (self.start_best, self.start_any):
            model.solve()
            if model.status == gp.ModelStatus.OptimalGlobal:
                return self.y.records["level"].to_numpy()
        raise RuntimeError("the dual of Q is infeasible")

    def project(self, w):
        if not self.n_cuts:
            return np.maximum(w, 0) if self.inequality else w
        self.point.setRecords(w)
        self.projection.solve()
        assert self.projection.status in OPTIMAL
        return self.y.records["level"].to_numpy()

    def subproblem(self, y, w, feasibility_cuts):
        """Minimize over Ax = b, x >= 0; with feasibility cuts, move y until the subproblem is bounded."""
        while True:
            self.price.setRecords(self.c - y @ self.E)
            self.sub.solve()
            if self.sub.status == gp.ModelStatus.OptimalGlobal:
                return y, self.x.records["level"].to_numpy(), float(y @ self.h) + self.sub.objective_value
            if not feasibility_cuts:
                return y, None, None
            self.rays.solve()
            assert self.rays.status == gp.ModelStatus.OptimalGlobal and self.rays.objective_value < 0
            r = self.ray.records["level"].to_numpy()
            name = str(self.n_cuts)
            self.lhs[name, self.i] = gp.Parameter(self.m, "new_lhs", domain=self.i, records=self.E @ r)[self.i]
            self.rhs[name] = float(self.c @ r)
            self.active[name] = True
            self.n_cuts += 1
            y = self.project(w)

    def run(self, maxit=500, step="Polyak", constant=0.1, target_rel=0.0, smart_start=False, feasibility_cuts=False):
        """Returns the values v(y) of all iterations and the number of feasibility cuts."""
        target = self.z + target_rel * abs(self.z)
        self.n_cuts = 0
        self.active.setRecords([])
        y = self.smart_start() if smart_start else np.zeros(len(self.h))
        if not self.frozen:
            self.sub.freeze(modifiables=[self.price])
            self.frozen = True
        y, x, v = self.subproblem(y, y.copy(), feasibility_cuts)
        assert x is not None, "unbounded at the starting point"
        values = [v]
        for k in range(1, maxit):
            g = self.h - self.E @ x
            if g @ g == 0:
                break
            size = {"Harmonic": 1 / k, "Constant": constant, "Polyak": (target - v) / (g @ g)}[step]
            w = y + size * g
            y, x, v = self.subproblem(self.project(w), w, feasibility_cuts)
            if x is None:
                break
            values.append(v)
        return values, self.n_cuts
