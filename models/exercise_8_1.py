"""Dual of task scheduling: a longest path from the start to the end task (Exercise 8.1).

The dual sends one unit of flow through the precedence network. By total unimodularity it has an integer optimal
solution, a critical path.
"""

import gamspy as gp
from _tasks import DURATION, PREDECESSORS


def solve():
    m = gp.Container()
    task = gp.Set(m, "task", records=[*DURATION, "end"])
    after = gp.Alias(m, "after", alias_with=task)
    precedes = gp.Set(
        m, "precedes", domain=[task, task], records=[(q, k) for k, qs in PREDECESSORS.items() for q in qs]
    )
    d = gp.Parameter(m, "d", domain=task, records=list(DURATION.items()))
    flow = gp.Variable(m, "flow", type="positive", domain=[task, task], description="multiplier of a precedence")
    balance = gp.Equation(m, "balance", domain=task)
    balance[task].where[~gp.Set(m, "source", domain=task, records=["start"])[task]] = (
        gp.Sum(precedes[after, task], flow[after, task]) - gp.Sum(precedes[task, after], flow[task, after])
        == gp.Number(1).where[gp.Set(m, "sink", domain=task, records=["end"])[task]]
    )
    longest = gp.Model(
        m,
        "longest",
        equations=[balance],
        problem="LP",
        sense="MAX",
        objective=gp.Sum(precedes[task, after], d[task] * flow[task, after]),
    )
    longest.solve()
    assert longest.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": longest.objective_value,
        "critical_arcs": sorted(f"{a}-{b}" for (a, b), v in flow.toDict().items() if v > 0.5),
    }


if __name__ == "__main__":
    print(solve())
