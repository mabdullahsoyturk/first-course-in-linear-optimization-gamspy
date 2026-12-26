"""Largest matching and smallest vertex cover of a bipartite graph (Corollary 8.12), with a made-up graph."""

import gamspy as gp

EDGES = {
    "a0": ["b0", "b1"],
    "a1": ["b0"],
    "a2": ["b1"],
    "a3": ["b1", "b2", "b3", "b4"],
    "a4": ["b3"],
    "a5": ["b0", "b1"],
    "a6": ["b4", "b5"],
}


def solve():
    m = gp.Container()
    v = gp.Set(m, "v", records=[*EDGES, *(f"b{k}" for k in range(6))], description="vertices")
    w = gp.Alias(m, "w", alias_with=v)
    edge = gp.Set(m, "edge", domain=[v, v], records=[(a, b) for a, bs in EDGES.items() for b in bs])
    x = gp.Variable(m, "x", type="positive", domain=[v, v])
    meets = gp.Equation(m, "meets", domain=v)
    meets[v] = gp.Sum(edge[v, w], x[v, w]) + gp.Sum(edge[w, v], x[w, v]) <= 1
    matching = gp.Model(m, "matching", equations=[meets], problem="LP", sense="MAX", objective=gp.Sum(edge, x[edge]))
    matching.solve()
    assert matching.status == gp.ModelStatus.OptimalGlobal

    y = gp.Variable(m, "y", type="positive", domain=v)
    covered = gp.Equation(m, "covered", domain=[v, v])
    covered[edge[v, w]] = y[v] + y[w] >= 1
    cover = gp.Model(m, "cover", equations=[covered], problem="LP", sense="MIN", objective=gp.Sum(v, y[v]))
    cover.solve()
    assert cover.status == gp.ModelStatus.OptimalGlobal
    return {"matching": matching.objective_value, "cover": cover.objective_value}


if __name__ == "__main__":
    print(solve())
