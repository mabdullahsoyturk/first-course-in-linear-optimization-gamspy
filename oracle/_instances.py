"""Write the random instances of the notebooks to data/, drawn by the code of the notebooks themselves."""

import json
from pathlib import Path

import numpy as np
from _notebooks import run

DATA = Path(__file__).resolve().parent.parent / "data"

SUBGRADIENT = {
    "subgrad_default": {},
    "subgrad_figure_7_4": {"MixedSignA": True, "d": 200, "seed": 25},
    "subgrad_figure_7_5": {"InequalityConstraint": False, "n": 100, "d": 60, "m": 30, "seed": 3},
}


def write(name, **arrays):
    # the entries of E and A are multiples of 0.01; rounding only removes noise in the 15th digit
    record = {k: v if isinstance(v, bool | int) else np.round(v, 14).tolist() for k, v in arrays.items()}
    (DATA / f"{name}.json").write_text(json.dumps(record) + "\n")


def subgradient_instances(ns):
    for name, options in SUBGRADIENT.items():
        inst = ns["make_instance"](**options)
        write(name, **{k: inst[k] for k in ("E", "A", "h", "b", "c", "InequalityConstraint")})


def main(folder):
    ns = run(folder, "MatrixLP")
    (DATA / "matrix_lp.json").write_text(json.dumps({k: ns[k].tolist() for k in "ABDbgcf"}) + "\n")
    ns = run(folder, "Decomp", stop=2)
    write("decomp", **{k: ns[k] for k in "EAhbc"})
    subgradient_instances(run(folder, "SubgradProj", stop=2))
    ns = run(folder, "UFL", stop=2)
    (DATA / "ufl.json").write_text(
        json.dumps({k: ns[k].tolist() for k in ("fPx", "fPy", "cPx", "cPy", "demand", "f")}) + "\n"
    )


def sparse_solution(seed=0, rows=50, columns=500):
    """Instance suggested in the hint of Exercise 2.2."""
    rng = np.random.default_rng(seed)
    matrix = rng.integers(0, 2, size=(rows, columns))
    hidden = rng.uniform(-1, 1, size=rows // 2)
    record = {"A": ["".join(map(str, row)) for row in matrix], "z": np.round(hidden, 6).tolist()}
    (DATA / "sparse_solution.json").write_text(json.dumps(record) + "\n")
