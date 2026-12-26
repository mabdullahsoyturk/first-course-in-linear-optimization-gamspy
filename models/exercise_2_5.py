"""Task scheduling with precedences: earliest possible end of a project (Exercise 2.5), with made-up data."""

import gamspy as gp
from _tasks import DURATION, PREDECESSORS


def solve():
    m = gp.Container()
    task = gp.Set(m, "task", records=[*DURATION, "end"])
    before = gp.Alias(m, "before", alias_with=task)
    precedes = gp.Set(
        m, "precedes", domain=[task, task], records=[(q, k) for k, qs in PREDECESSORS.items() for q in qs]
    )
    d = gp.Parameter(m, "d", domain=task, records=list(DURATION.items()))
    t = gp.Variable(m, "t", type="positive", domain=task, description="start time")
    t.fx["start"] = 0
    precedence = gp.Equation(m, "precedence", domain=[task, task])
    precedence[precedes[before, task]] = t[task] >= t[before] + d[before]
    schedule = gp.Model(m, "schedule", equations=[precedence], problem="LP", sense="MIN", objective=1 * t["end"])
    schedule.solve()
    assert schedule.status == gp.ModelStatus.OptimalGlobal
    return {"objective": schedule.objective_value, "start": t.toDict()}


if __name__ == "__main__":
    print(solve())
