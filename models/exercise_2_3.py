"""Matching blood supply and demand of the types O, A, B and AB (Exercise 2.3).

The data are made up. Arcs exist only for compatible ABO types. A dummy demand node collects the leftover supply; its
arc costs are higher for more versatile blood that is used up, that is, leftover O is worth most, AB least.
"""

import gamspy as gp
from _multi_commodity_flow import min_cost_flow

SUPPLY = {"O": 50, "A": 45, "B": 20, "AB": 10}
DEMAND = {"O": 38, "A": 40, "B": 17, "AB": 12}
DONATES_TO = {"O": ["O", "A", "B", "AB"], "A": ["A", "AB"], "B": ["B", "AB"], "AB": ["AB"]}
VERSATILITY = {"O": 3, "A": 1, "B": 1, "AB": 0}  # value of one unit left over


def solve():
    supply = {f"have_{k}": [v] for k, v in SUPPLY.items()} | {f"need_{k}": [-v] for k, v in DEMAND.items()}
    supply["left"] = [sum(DEMAND.values()) - sum(SUPPLY.values())]
    arcs = {(f"have_{k}", f"need_{r}"): [1000, 0] for k, types in DONATES_TO.items() for r in types}
    arcs |= {(f"have_{k}", "left"): [1000, -v] for k, v in VERSATILITY.items()}
    model, x = min_cost_flow(supply, arcs)
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": -model.objective_value,
        "leftover": {k: x[f"have_{k}", "left", "1"] for k in SUPPLY},
        "allocation": {f"{i}-{j}": v for (i, j, _), v in x.items() if j != "left" and v > 1e-9},
    }


if __name__ == "__main__":
    print(solve())
