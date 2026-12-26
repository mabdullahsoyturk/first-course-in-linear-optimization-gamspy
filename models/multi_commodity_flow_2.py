"""Two-commodity network flow whose LP optimum is fractional (Multi-commodityFlow.ipynb, Example 8.8).

With integer flows the problem is infeasible, although all data are integer.
"""

import gamspy as gp
from _multi_commodity_flow import min_cost_flow

SUPPLY = {1: [1, 0], 2: [0, -1], 3: [0, 0], 4: [0, 0], 5: [0, 0], 6: [0, 0], 7: [0, 1], 8: [-1, 0]}
ARCS = {
    (i, j): [1, 1, 1]
    for i, j in [(1, 2), (1, 3), (2, 5), (3, 4), (4, 1), (4, 7), (5, 6), (6, 2), (6, 8), (7, 3), (7, 8), (8, 5)]
}


def solve():
    relaxation, x = min_cost_flow(SUPPLY, ARCS)
    assert relaxation.status == gp.ModelStatus.OptimalGlobal
    integer, _ = min_cost_flow(SUPPLY, ARCS, integer=True)
    return {
        "objective": relaxation.objective_value,
        "largest_flow": max(x.values()),
        "integer_infeasible": integer.status
        in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.IntegerInfeasible, gp.ModelStatus.InfeasibleNoSolution),
    }


if __name__ == "__main__":
    print(solve())
