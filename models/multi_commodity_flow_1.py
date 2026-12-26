"""Single-commodity min-cost network flow with an integer optimal flow (Multi-commodityFlow.ipynb, Example 2.1)."""

import gamspy as gp
from _multi_commodity_flow import min_cost_flow

SUPPLY = {1: [12], 2: [6], 3: [-2], 4: [0], 5: [-9], 6: [-7]}
ARCS = {  # (tail, head): [capacity, cost]
    (1, 2): [6, 2],
    (1, 3): [8, -5],
    (2, 4): [5, 3],
    (2, 5): [7, 12],
    (3, 5): [5, -9],
    (4, 5): [8, 2],
    (4, 6): [5, 0],
    (5, 6): [5, 4],
}


def solve():
    model, x = min_cost_flow(SUPPLY, ARCS)
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "flow": {f"{i}-{j}": x[str(i), str(j), "1"] for i, j in ARCS}}


if __name__ == "__main__":
    print(solve())
