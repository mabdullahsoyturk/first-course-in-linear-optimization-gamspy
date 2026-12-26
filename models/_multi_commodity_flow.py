"""Multi-commodity min-cost network flow, shared by the two examples of Multi-commodityFlow.ipynb."""

import gamspy as gp


def min_cost_flow(supply, arcs, integer=False):
    """supply: {node: [supply of commodity 1, ...]}; arcs: {(tail, head): [capacity, cost of commodity 1, ...]}."""
    commodities = [str(k + 1) for k in range(len(next(iter(supply.values()))))]
    m = gp.Container()
    v = gp.Set(m, "v", records=list(supply), description="nodes")
    k = gp.Set(m, "k", records=commodities, description="commodities")
    w = gp.Alias(m, "w", alias_with=v)
    arc = gp.Set(m, "arc", domain=[v, w], records=list(arcs))
    u = gp.Parameter(m, "u", domain=[v, w], records=[(*e, d[0]) for e, d in arcs.items()], description="capacity")
    c = gp.Parameter(
        m,
        "c",
        domain=[v, w, k],
        records=[(*e, h, d[1 + n]) for e, d in arcs.items() for n, h in enumerate(commodities)],
    )
    b = gp.Parameter(
        m, "b", domain=[v, k], records=[(n, h, s[r]) for n, s in supply.items() for r, h in enumerate(commodities)]
    )

    x = gp.Variable(m, "x", type="integer" if integer else "positive", domain=[v, w, k], description="flow")
    capacity = gp.Equation(m, "capacity", domain=[v, w])
    capacity[arc[v, w]] = gp.Sum(k, x[v, w, k]) <= u[v, w]
    conservation = gp.Equation(m, "conservation", domain=[v, k])
    conservation[v, k] = gp.Sum(arc[v, w], x[v, w, k]) - gp.Sum(arc[w, v], x[w, v, k]) == b[v, k]
    flow = gp.Model(
        m,
        "flow",
        equations=[capacity, conservation],
        problem="MIP" if integer else "LP",
        sense="MIN",
        objective=gp.Sum((arc[v, w], k), c[v, w, k] * x[v, w, k]),
    )
    flow.solve()
    levels = {} if x.records is None else {tuple(r[:3]): r[3] for r in x.records.itertuples(index=False)}
    return flow, levels
