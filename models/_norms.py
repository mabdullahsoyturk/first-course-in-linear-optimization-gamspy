"""Norm minimization over a linear system (Section 2.2)."""

import gamspy as gp


def minimize_norm(A, b, norm):
    """min ||x|| subject to Ax = b for the 1-norm or the infinity-norm; returns the value and x."""
    m = gp.Container()
    j = gp.Set(m, "j", records=range(A.shape[1]))
    i = gp.Set(m, "i", records=range(A.shape[0]))
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    rhs = gp.Parameter(m, "rhs", domain=i, records=b)
    x = gp.Variable(m, "x", domain=j)
    t = gp.Variable(m, "t", domain=j if norm == 1 else None, description="bound on |x|")
    bound = t[j] if norm == 1 else t
    above = gp.Equation(m, "above", domain=j)
    above[j] = bound - x[j] >= 0
    below = gp.Equation(m, "below", domain=j)
    below[j] = bound + x[j] >= 0
    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = gp.Sum(j, a[i, j] * x[j]) == rhs[i]
    model = gp.Model(
        m,
        "norm",
        equations=[above, below, balance],
        problem="LP",
        sense="MIN",
        objective=gp.Sum(j, t[j]) if norm == 1 else t,
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value, x.records["level"].to_numpy()
