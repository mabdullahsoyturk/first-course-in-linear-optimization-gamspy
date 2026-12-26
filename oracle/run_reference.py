"""Record the reference values in oracle/expected.json.

    python oracle/run_reference.py <folder with the unzipped JLee.4.50.software.zip>

The notebooks of the book are executed with gurobipy (its size-limited license is enough), sympy and pycddlib. Exercises
have no published solution; their references are closed forms, enumerations, or scipy, networkx and HiGHS models.
Needs: gurobipy, sympy, pycddlib-standalone, scipy, networkx, matplotlib, plotly, seaborn.
"""

import json
import math
import re
import sys
from itertools import combinations, permutations, product
from pathlib import Path

import _instances
import networkx as nx
import numpy as np
from _notebooks import run
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, linprog, milp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
FOLDER = Path(sys.argv[1]).resolve()
CASES = {}


def record(model, source, kind, expected, note=None, **tolerances):
    entry = {"source": source, "kind": kind, "expected": expected}
    if note:
        entry["note"] = note
    CASES[f"models/{model}.py"] = entry | tolerances
    print(model, str(expected)[:150], flush=True)


def lp(c, **kwargs):
    result = linprog(c, method="highs", **kwargs)
    assert result.status == 0, result.message
    return float(result.fun)


def mip(c, A, lower, upper, integrality=1, bounds=None):
    result = milp(
        c,
        constraints=LinearConstraint(A, lower, upper),
        integrality=integrality,
        bounds=bounds or Bounds(0, np.inf),
        options={"mip_rel_gap": 0},
    )
    assert result.status == 0, result.message
    return float(result.fun)


def floats(values):
    return [float(v) for v in values]


def dual_vertices_value(A, b, c):
    """min c'x, Ax = b, x >= 0 as the largest y'b over the dual feasible bases."""
    A, b, c = (np.array(v, dtype=float) for v in (A, b, c))
    best = -math.inf
    for beta in combinations(range(A.shape[1]), A.shape[0]):
        if abs(np.linalg.det(A[:, beta])) > 1e-9:
            y = np.linalg.solve(A[:, beta].T, c[list(beta)])
            if (y @ A <= c + 1e-9).all():
                best = max(best, float(y @ b))
    return best


def notebooks():
    ns = run(FOLDER, "Production")
    model, x, m, n = ns["model"], ns["x"], ns["m"], ns["n"]
    rows = [model.getConstrByName(f"r{i}") for i in range(m)]
    record(
        "production",
        "Production.ipynb",
        "executed",
        {
            "objective": model.ObjVal,
            "x": floats(x.X),
            "dual_slack": floats(x.RC),
            "y": [r.Pi for r in rows],
            "slack": [r.Slack for r in rows],
            "rhs_range": [[r.SARHSLow - r.RHS, r.SARHSUp - r.RHS if r.SARHSUp < 1e50 else math.inf] for r in rows],
            "cost_range": [[float(x[j].SAObjLow - ns["c"][j]), float(x[j].SAObjUp - ns["c"][j])] for j in range(n)],
        },
    )
    record(
        "exercise_2_1",
        "JLee.4.50.pdf, Exercise 2.1",
        "derived",
        {"objective": model.ObjVal, "y": [r.Pi for r in rows], "x": floats(x.X)},
        "primal optimum and duals of the production problem from Production.ipynb, by strong duality",
    )
    A, b, c = ns["A"], ns["b"], ns["c"]
    from exercise_6_2 import GRID

    standard = np.hstack([A, np.eye(3)])
    values = [-dual_vertices_value(standard, [b0, *b[1:]], [*(-c), 0, 0, 0]) for b0 in GRID]
    record(
        "exercise_6_2",
        "JLee.4.50.pdf, Exercise 6.2",
        "derived",
        {"values": values, "infeasible_below_zero": True},
        "largest value over all dual feasible bases",
    )

    ns = run(FOLDER, "MatrixLP")
    record(
        "matrix_lp",
        "MatrixLP.ipynb",
        "executed",
        {
            "objective": ns["model"].ObjVal,
            "x": floats(ns["x"].X),
            "w": floats(ns["w"].X),
            "y": floats(ns["constraints1"].Pi),
            "v": floats(ns["constraints2"].Pi),
        },
    )
    value = ns["model"].ObjVal
    record(
        "exercise_1_7",
        "JLee.4.50.pdf, Exercise 1.7",
        "executed",
        {k: value for k in ("objective", "dual", "standard", "standard_dual")},
        "optimal value of MatrixLP.ipynb; all four problems have the same value by strong duality",
    )

    ns = run(FOLDER, "Multi-commodityFlow")
    record(
        "multi_commodity_flow_1",
        "Multi-commodityFlow.ipynb",
        "executed",
        {"objective": ns["model"].ObjVal, "flow": {f"{i}-{j}": ns["x"][(i, j), 1].X for i, j in ns["Arcs"]}},
    )
    ns = run(FOLDER, "Multi-commodityFlow", patch=lambda s: s.replace("Example=1 ", "Example=2 "))
    objective = ns["model"].ObjVal
    try:
        run(
            FOLDER,
            "Multi-commodityFlow",
            patch=lambda s: s.replace("Example=1 ", "Example=2 ").replace("solveLPOnly=True", "solveLPOnly=False"),
        )
        infeasible = False
    except Exception as error:  # the notebook raises StopExecution when the model has no solution
        infeasible = type(error).__name__ == "StopExecution"
    record(
        "multi_commodity_flow_2",
        "Multi-commodityFlow.ipynb",
        "executed",
        {"objective": objective, "largest_flow": max(v.X for v in ns["x"].values()), "integer_infeasible": infeasible},
        "Example = 2; the book gives cost 8 and flows of 0 and 1/2",
    )

    from circle import points

    ns = run(FOLDER, "Circle")
    T = np.array(ns["T"][:10], dtype=float)
    assert np.allclose(T, points())
    # x = 0 is optimal iff the dual (y, s): y'a_j + s <= c_j has a solution with s = 0
    value = lp(T[:, 2], A_eq=T[:, :2].T, b_eq=[0, 0], A_ub=[[1] * 10], b_ub=[1])
    record(
        "circle",
        "Circle.ipynb",
        "derived",
        {"objective": value, "points": T.tolist()},
        "points from the executed notebook, LP value from HiGHS; the notebook itself only draws the points",
    )

    ns = run(FOLDER, "Decomp", stop=3)  # the comparison LP and the decomposition are in the same cell
    record(
        "decomp",
        "Decomp.ipynb",
        "executed",
        {k: ns["modelQ"].ObjVal for k in ("objective", "lp_value", "recovered")} | {"violation": 0},
        f"decomposition of the notebook: {ns['modelM'].ObjVal:.9f}; the number of columns is solver dependent",
    )


def subgradient():
    ns = run(FOLDER, "SubgradProj", stop=2)
    make, solve = ns["make_instance"], ns["run_subgradient"]
    inst = make(**_instances.SUBGRADIENT["subgrad_default"])
    runs = {f"best_v_target_{t:+.2f}": solve(inst, TargetRel=t) for t in (-0.02, 0.0, 0.1)}
    record(
        "subgrad_proj",
        "SubgradProj.ipynb",
        "executed",
        {"objective": inst["z"], "first_v": float(next(iter(runs.values()))["values"][0])}
        | {k: float(v["bestlb"]) for k, v in runs.items()},
        "the iterates coincide with those of the notebook although the subproblems have different solvers",
    )
    inst = make(**_instances.SUBGRADIENT["subgrad_figure_7_4"])
    best = {
        s: float(solve(inst, MAXIT=250, StepSizeRule=s, SmartInitialization=True)["bestlb"])
        for s in ("Harmonic", "Polyak")
    }
    record(
        "subgrad_proj_figure_7_4",
        "SubgradProj.ipynb",
        "executed",
        {
            "objective": inst["z"],
            "lower_bounds": max(best.values()) <= inst["z"],
            "polyak_closer": best["Polyak"] > best["Harmonic"],
        },
        f"the starting point is not unique, so the paths differ; best bounds of the notebook: {best}",
    )
    first = float(solve(inst, MAXIT=1, FeasibilityCuts=True)["values"][0])
    runs = {s: solve(inst, MAXIT=60, StepSizeRule=s, FeasibilityCuts=True) for s in ("Polyak", "Harmonic", "Constant")}
    record(
        "exercise_7_6",
        "SubgradProj.ipynb",
        "executed",
        {"objective": inst["z"]} | {s.lower(): {"iterations": 60, "cuts_needed": True} for s in runs},
        "the path depends on the rays; notebook: "
        + ", ".join(f"{s} {r['bestlb']:.4f} with {r['ncuts']} cuts" for s, r in runs.items())
        + f", first {first:.4f}",
    )
    inst = make(**_instances.SUBGRADIENT["subgrad_figure_7_5"])
    out = {"objective": inst["z"]}
    for step in ("Harmonic", "Polyak"):
        v = solve(inst, MAXIT=50, StepSizeRule=step)["values"]
        out[step.lower()] = {
            "first_v": float(v[0]),
            "best_v": float(max(v)),
            "decreases": int(sum(b < a for a, b in zip(v, v[1:]))),
        }
    record("subgrad_proj_figure_7_5", "SubgradProj.ipynb", "executed", out, "the book also states 17 and 20 decreases")


def cutting_stock():
    from _patterns import DEMANDS, ROLL, WIDTHS, all_patterns

    ns = run(FOLDER, "CSP")
    lp_values = floats(ns["results2"])
    rounded = float(re.search(r"Number of rolls used: ([\d.]+)", ns["_stdout"]).group(1))
    record(
        "csp",
        "CSP.ipynb",
        "executed",
        {
            "objective": lp_values[-1],
            "lp_values": lp_values,
            "patterns": ns["nPAT"],
            "rounded_up": rounded,
            "integer_objective": ns["LP"].ObjVal,
        },
        "intermediate LP values and the integer value depend on the patterns that are generated",
    )

    patterns = np.array(all_patterns()).T
    n = patterns.shape[1]
    rolls = mip(np.ones(n), patterns, DEMANDS, np.inf)
    most = np.array([max(math.ceil(d / a) for d, a in zip(DEMANDS, col) if a) for col in patterns.T])
    kinds = {}
    for limit in (1378, 1379):
        A = np.block(
            [[patterns, np.zeros_like(patterns)], [np.ones((1, n)), np.zeros((1, n))], [np.eye(n), -np.diag(most)]]
        )
        kinds[str(limit)] = mip(
            np.r_[np.zeros(n), np.ones(n)],
            A,
            np.r_[DEMANDS, 0, np.full(n, -np.inf)],
            np.r_[np.full(5, np.inf), limit, np.zeros(n)],
            bounds=Bounds(0, np.r_[most, np.ones(n)]),
        )
    record(
        "exercise_7_8",
        "JLee.4.50.pdf, Exercise 7.8",
        "derived",
        {"patterns": 29, "objective": rolls, "relaxation": lp_values[-1], "fewest_patterns": kinds},
        "HiGHS over the enumerated patterns; 29 patterns and 1378 rolls are also stated in the book",
    )
    out = {}
    for blades in (1, 2, 3):
        allowed = [p for p in patterns.T if sum(p) <= blades + (int(p @ WIDTHS) == ROLL)]
        A = np.array(allowed).T
        out[str(blades)] = lp(np.ones(A.shape[1]), A_ub=-A, b_ub=-np.array(DEMANDS))
    record(
        "exercise_7_9",
        "JLee.4.50.pdf, Exercise 7.9",
        "derived",
        {"rolls_lp": out},
        "HiGHS over all patterns that the machine can cut",
    )


def pivots():
    def path(name):
        """Execute a pivot notebook and record the state after each call of pivot_algebra."""
        states = []
        ns = {"display": lambda *a: None, "__name__": "notebook"}

        def patch(code):
            return code.replace("pivot_algebra()", "pivot_algebra(); _states.append((list(beta), objval, list(ybar)))")

        ns["_states"] = states
        run(FOLDER, name, patch=lambda c: c if "def pivot_algebra" in c else patch(c), namespace=ns)
        return ns, states

    ns, states = path("pivot_example")
    optimal = dict(zip(ns["eta"], floats(ns["cbar_eta"])))
    record(
        "pivot_example",
        "pivot_example.ipynb",
        "executed",
        {
            "objective": float(ns["objval"]),
            "bases": [s[0] for s in states],
            "objectives": [float(s[1]) for s in states],
            "x": floats(ns["xbar"]),
            "y": floats(ns["ybar"]),
            "reduced_costs": [optimal.get(j, 0.0) for j in range(6)],
        },
    )

    def columns(ns, start):
        return [[*floats(ns["A"][:, j]), float(ns["c"][j])] for j in range(start, ns["n"])]

    ns, states = path("pure_gomory_example_1")
    # optimal bases of the three rounds; the notebook calls pivot_algebra once more after each round of cuts
    rounds = [states[0], states[3], states[5]]
    record(
        "pure_gomory_example_1",
        "pure_gomory_example_1.ipynb",
        "executed",
        {
            "objective": float(ns["objval"]),
            "y": floats(ns["ybar"]),
            "bounds": [float(s[1]) for s in rounds],
            "solutions": [floats(s[2]) for s in rounds],
            "cuts": columns(ns, 5),
        },
    )
    ns, states = path("pure_gomory_example_2")
    rounds = states[::2]
    record(
        "pure_gomory_example_2",
        "pure_gomory_example_2.ipynb",
        "executed",
        {
            "objective": float(ns["objval"]),
            "y": floats(ns["ybar"]),
            "solutions": [floats(s[2]) for s in rounds],
            "rounds": {"1": 2, "2": 4, "3": 6},
        },
        "the notebook states that 2k rounds are needed",
    )
    ns, states = path("mixed_gomory_example_1")
    rounds = [states[0], states[3], states[5]]
    record(
        "mixed_gomory_example_1",
        "mixed_gomory_example_1.ipynb",
        "executed",
        {
            "objective": float(ns["objval"]),
            "y": floats(ns["ybar"]),
            "solutions": [floats(s[2]) for s in rounds],
            "cuts": columns(ns, 4),
        },
    )


SETUP = """
m, n = A.shape
eta = [j for j in range(n) if j not in beta]
A_beta = copy.copy(A[:, beta]); A_eta = copy.copy(A[:, eta])
c_beta = copy.copy(c[beta, 0]); c_eta = copy.copy(c[eta, 0])
Perturb = False
"""


def pivot_tools(A, b, c, beta):
    """The namespace of pivot_tools.ipynb with the given data (exact arithmetic)."""
    ns = run(FOLDER, "pivot_tools")
    sym = ns["sym"]
    exact = lambda v: sym.nsimplify(v) if isinstance(v, float) else v  # noqa: E731
    ns.update(
        A=sym.Matrix(A).applyfunc(exact),
        b=sym.Matrix(b).applyfunc(exact),
        c=sym.Matrix(c).applyfunc(exact),
        beta=list(beta),
    )
    exec(SETUP, ns)
    return ns


def simplex(ns):
    """Pivot to optimality with the functions of the notebook; ratios are compared for a small symbolic epsilon."""
    eps, sym = ns["eps"], ns["sym"]
    small = sym.Rational(1, 10**6)
    while True:
        ns["pivot_algebra"]()
        negative = [k for k in range(ns["n"] - ns["m"]) if ns["cbar_eta"][k] < 0]
        if not negative:
            return "optimal"
        entering = min(negative, key=lambda k: ns["cbar_eta"][k])
        ns["pivot_ratios"](entering)
        ratios = [r.subs(eps, small) if r != sym.oo else math.inf for r in ns["ratios"]]
        if min(ratios) == math.inf:
            return "unbounded"
        ns["pivot_swap"](entering, ratios.index(min(ratios)))


def gomory():
    from exercise_8_11 import A, B, C

    out = {}
    for kind in ("pure", "mixed"):
        ns = pivot_tools(A, B, C, [0, 1])
        ns["pivot_perturb"]("I")
        values, sources = [], []
        while True:
            assert simplex(ns) == "optimal"
            value = ns["ybar"].dot(ns["b"].subs(ns["eps"], 0))
            values.append(float(value))
            if not value.is_integer:
                source = "obj"
            else:
                source = next((i for i in range(2) if not ns["ybar"][i].is_integer), None)
            if source is None:
                break
            sources.append(str(source))
            ns[f"{kind}_gomory"](source)
        cuts = [[*floats(ns["A"][:, j]), float(ns["c"][j])] for j in range(5, ns["n"])]
        out[kind] = {
            "objective": values[-1],
            "y": floats(ns["ybar"]),
            "bounds": values,
            "sources": sources,
            "cuts": cuts,
        }
    record(
        "exercise_8_11",
        "pivot_tools.ipynb",
        "executed",
        out,
        "functions of the notebook in exact arithmetic with a symbolic perturbation; pivot loop in run_reference.py",
    )

    def strengthened(ns, i):
        """Cut of Exercise 8.12 b with the t of part d, in exact arithmetic."""
        sym = ns["sym"]
        h = ns["A_beta"].inv()[:, i]
        f = ns["ybar"][i] - sym.floor(ns["ybar"][i])
        t = h.applyfunc(lambda v: -sym.floor(v) if v - sym.floor(v) <= f else -sym.ceiling(v))
        g = sym.eye(2)[:, i] + ns["A_beta"] * t
        r = (h + t).applyfunc(lambda v: sym.Max(0, -v))
        column = ns["A_beta"] * r - (f - 1) * g
        cost = ns["c_beta"].dot(r) - (f - 1) * sym.floor(ns["ybar"].dot(g))
        return column, cost

    first = {}
    for kind in ("pure", "mixed"):
        ns = pivot_tools(A, B, C, [0, 1])
        ns["pivot_algebra"]()
        ns[f"{kind}_gomory"](0)
        first[kind] = [*floats(ns["A"][:, 5]), float(ns["c"][5])]
    ns = pivot_tools(A, B, C, [0, 1])
    values = []
    while True:
        assert simplex(ns) == "optimal"
        values.append(float(ns["objval"]))
        i = next((i for i in range(2) if not ns["ybar"][i].is_integer), None)
        if i is None:
            break
        column, cost = strengthened(ns, i)
        first.setdefault("strengthened", [*floats(column), float(cost)])
        columns = ns["A"].row_join(column)
        ns = pivot_tools(columns, ns["b"], ns["c"].col_join(ns["sym"].Matrix([cost])), ns["beta"])
    record(
        "exercise_8_12",
        "JLee.4.50.pdf, Exercise 8.12",
        "derived",
        {"objective": values[-1], "y": floats(ns["ybar"]), "first_cuts": first, "bounds": values},
        "exact arithmetic with the formulas of the exercise; the pure and mixed cuts are computed by pivot_tools.ipynb",
    )

    from exercise_8_10 import EXAMPLES

    out = {}
    for name, data in EXAMPLES.items():
        A, b, c = map(np.array, data)
        points = (np.array(y) for y in product(range(30), repeat=len(b)))
        best = max(int(y @ b) for y in points if (y @ A <= c).all())
        out[name] = {"objective": best, "relaxation": -lp(-b, A_ub=A.T, b_ub=c, bounds=(None, None))}
    record(
        "exercise_8_10",
        "JLee.4.50.pdf, Exercise 8.10",
        "derived",
        out,
        "enumeration of the integer points; HiGHS relaxation",
    )

    from branch_and_bound import EXAMPLES as BRANCH

    out = {}
    for name, (A, b, c, integers) in BRANCH.items():
        best = -math.inf
        for y1 in range(-60, 61):  # for a fixed y1 the problem in y0 is an interval; b[0] is positive
            above = [(cj - a1 * y1) / a0 for a0, a1, cj in zip(*A, c) if a0 > 0]
            below = [(cj - a1 * y1) / a0 for a0, a1, cj in zip(*A, c) if a0 < 0]
            y0 = min(above)
            if 0 in integers:
                y0 = math.floor(y0 + 1e-9)
            if y0 >= max(below) - 1e-9 and all(a1 * y1 <= cj for a0, a1, cj in zip(*A, c) if a0 == 0):
                best = max(best, b[0] * y0 + b[1] * y1)
        out[name] = {"objective": best}
    record(
        "branch_and_bound",
        "JLee.4.50.pdf, Section 8.4",
        "derived",
        out,
        "enumeration of y1; the book finds the same values 460 and 24 with cutting planes",
    )


def simplex_exercises():
    from _circle import circle, cycle
    from exercise_4_1 import EXAMPLES, PIVOT_EXAMPLE

    out = {}
    for name, (A, b, c, _) in EXAMPLES.items():
        result = linprog(c, A_eq=A, b_eq=b, method="highs")
        out[name] = {"status": {0: "optimal", 2: "infeasible", 3: "unbounded"}[result.status]}
        if result.status == 0:
            out[name] |= {"objective": float(result.fun), "x": floats(result.x)}
    out["pivot_example"] = [dual_vertices_value(*PIVOT_EXAMPLE)] * 3
    record(
        "exercise_4_1",
        "JLee.4.50.pdf, Exercise 4.1",
        "derived",
        out,
        "HiGHS, and enumeration of the dual feasible bases",
    )

    out = {}
    for k in (5, 6, 7):
        A, _, c = circle(k)
        A, c = np.array(A), np.array(c)
        costs, elements = [], []
        bases = cycle(k)
        for old, new in zip(bases, bases[1:]):
            entering, leaving = (set(new) - set(old)).pop(), (set(old) - set(new)).pop()
            inverse = np.linalg.inv(A[:, old])
            costs.append(float(c[entering] - c[list(old)] @ inverse @ A[:, entering]))
            elements.append(float((inverse @ A[:, entering])[old.index(leaving)]))
        out[f"k={k}"] = {
            "pivots": 2 * k,
            "legal": True,
            "reduced_costs": costs,
            "pivot_elements": elements,
            "objective": 0.0,
        }
    record(
        "exercise_4_4",
        "JLee.4.50.pdf, Exercise 4.4",
        "derived",
        out,
        "numpy linear algebra for the bases given in the exercise",
    )
    A, b, c = circle(5)
    ns = pivot_tools(A, b, c, [0, 1])
    ns.update(A=ns["sym"].Matrix(A), c=ns["sym"].Matrix(c))
    exec(SETUP, ns)
    ns["pivot_perturb"]()
    status = simplex(ns)
    record(
        "exercise_4_5",
        "pivot_tools.ipynb",
        "executed",
        {"status": status, "objective": 0.0, "decreasing": True},
        f"notebook functions with a symbolic perturbation; final basis {sorted(ns['beta'])}",
    )

    out = [{"objective": 0.0, "min": floats(p), "max": floats(p)} for p in ((1, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 1))]
    record(
        "exercise_3_5",
        "JLee.4.50.pdf, Exercises 3.4 and 3.5",
        "derived",
        {"points": out},
        "the optimal value zero forces the variables outside the support to zero, which leaves only the extreme point",
    )

    import gurobipy as grb
    from exercise_6_6 import A, B, C

    model = grb.Model()
    model.Params.OutputFlag = 0
    x = model.addMVar(6)
    model.setObjective(np.array(C) @ x)
    model.addConstr(np.array(A) @ x == np.array(B))
    model.optimize()
    ends = lambda j: [float(v) if abs(v) < 1e50 else math.copysign(math.inf, v) for v in (x[j].SAObjLow, x[j].SAObjUp)]  # noqa: E731
    record(
        "exercise_6_6",
        "JLee.4.50.pdf, Exercise 6.6",
        "derived",
        {"objective": model.ObjVal, "cost_range": [[v - C[j] for v in ends(j)] for j in range(6)]},
        "attributes SAObjLow and SAObjUp of gurobipy, as the exercise suggests",
    )
    from exercise_6_7 import RIGHT_HAND_SIDES

    record(
        "exercise_6_7",
        "JLee.4.50.pdf, Exercise 6.7",
        "derived",
        {"values": [-min(b) + 0.0 for b in RIGHT_HAND_SIDES], "dual_solutions": [[-1.0, 0.0], [0.0, -1.0]]},
        "f(b) = -min(b1, b2)",
    )


def modeling_exercises():
    _instances.sparse_solution()
    data = json.loads((ROOT / "data" / "sparse_solution.json").read_text())
    A = np.array([[int(v) for v in row] for row in data["A"]], dtype=float)
    b = A[:, : len(data["z"])] @ data["z"]
    n = A.shape[1]
    norm1 = lp(np.ones(2 * n), A_eq=np.hstack([A, -A]), b_eq=b)
    # the infinity norm of the shortest solution equals the largest b'y with ||A'y||_1 <= 1
    norm_inf = -lp(
        np.r_[-b, np.zeros(n)],
        A_ub=np.block([[A.T, -np.eye(n)], [-A.T, -np.eye(n)], [np.zeros(50), np.ones(n)]]),
        b_ub=np.r_[np.zeros(2 * n), 1],
        bounds=[(None, None)] * 50 + [(0, None)] * n,
    )
    record(
        "exercise_2_2",
        "JLee.4.50.pdf, Exercise 2.2",
        "derived",
        {"objective": norm1, "norm_inf": norm_inf},
        "HiGHS with split variables for the 1-norm and the dual problem for the infinity-norm",
    )

    from exercise_2_3 import DEMAND, DONATES_TO, SUPPLY, VERSATILITY

    pairs = [(k, r) for k, types in DONATES_TO.items() for r in types]
    A_eq = [[float(r == t) for _, r in pairs] for t in DEMAND]
    A_ub = [[float(k == t) for k, _ in pairs] for t in SUPPLY]
    cost = [VERSATILITY[k] for k, _ in pairs]
    best = sum(VERSATILITY[k] * v for k, v in SUPPLY.items()) - lp(
        cost, A_eq=A_eq, b_eq=list(DEMAND.values()), A_ub=A_ub, b_ub=list(SUPPLY.values())
    )
    record(
        "exercise_2_3",
        "JLee.4.50.pdf, Exercise 2.3",
        "derived",
        {"objective": best},
        "HiGHS on the transportation problem without the dummy node; the data are made up",
    )

    from exercise_2_4 import AVAILABLE, COST, FRACTIONS, REQUIRED, REVENUE

    # profit as a function of x only, with fractions written relative to the total of each product
    cells = [(i, j) for j in REQUIRED for i in AVAILABLE]
    A_ub, b_ub = [], []
    for i in AVAILABLE:
        A_ub.append([float(k == i) for k, _ in cells])
        b_ub.append(AVAILABLE[i])
    for j in REQUIRED:
        A_ub.append([-float(q == j) for _, q in cells])
        b_ub.append(-REQUIRED[j])
        for i in AVAILABLE:
            low, high = FRACTIONS[j][i]
            A_ub.append([(low - (k == i)) * (q == j) for k, q in cells])
            A_ub.append([((k == i) - high) * (q == j) for k, q in cells])
            b_ub += [0, 0]
    value = -lp([COST[i] - REVENUE[j] for i, j in cells], A_ub=A_ub, b_ub=b_ub)
    record(
        "exercise_2_4", "JLee.4.50.pdf, Exercise 2.4", "derived", {"objective": value}, "HiGHS; the data are made up"
    )

    from _tasks import DURATION, PREDECESSORS

    graph = nx.DiGraph()
    graph.add_weighted_edges_from((q, k, DURATION[q]) for k, qs in PREDECESSORS.items() for q in qs)
    length = nx.dag_longest_path_length(graph)
    critical = nx.dag_longest_path(graph)
    record(
        "exercise_2_5",
        "JLee.4.50.pdf, Exercise 2.5",
        "derived",
        {"objective": length},
        "longest path by networkx; the data are made up",
    )
    record(
        "exercise_8_1",
        "JLee.4.50.pdf, Exercise 8.1",
        "derived",
        {"objective": length, "critical_arcs": sorted(f"{a}-{b}" for a, b in zip(critical, critical[1:]))},
        "longest path by networkx",
    )

    from exercise_2_6 import INCOME, INFLOW, INTEREST, PERIODS

    # value of one dollar at the start of period t, by backward recursion: hold it, or invest it
    worth = {PERIODS + 1: 1.0}
    for t in range(PERIODS, 0, -1):
        choices = [(1 + INTEREST) * worth[t + 1]]
        choices += [sum(v * worth[t + n + 1] for n, v in enumerate(row) if t + n <= PERIODS) for row in INCOME.values()]
        worth[t] = max(choices)
    record(
        "exercise_2_6",
        "JLee.4.50.pdf, Exercise 2.6",
        "derived",
        {"objective": sum(p * worth[t + 1] for t, p in enumerate(INFLOW))},
        "dynamic programming over the value of a dollar; the data are made up",
    )


def integer_models():
    from exercise_8_3 import SYSTEMS

    largest = {}
    for inner, outer in permutations(SYSTEMS, 2):
        A = np.array([r for r, _ in SYSTEMS[inner]] + (-np.eye(4)).tolist(), dtype=float)
        b = np.array([r for _, r in SYSTEMS[inner]] + [0] * 4, dtype=float)
        vertices = []
        for rows in combinations(range(len(b)), 4):
            if abs(np.linalg.det(A[list(rows)])) > 1e-9:
                v = np.linalg.solve(A[list(rows)], b[list(rows)])
                if (A @ v <= b + 1e-9).all():
                    vertices.append(v)
        largest[f"{inner} in {outer}"] = [float(max(np.dot(r, v) for v in vertices)) for r, _ in SYSTEMS[outer]]
    contained = {k: all(v <= r + 1e-9 for v, (_, r) in zip(vs, SYSTEMS[k.split()[-1]])) for k, vs in largest.items()}
    record(
        "exercise_8_3",
        "JLee.4.50.pdf, Exercise 8.3",
        "derived",
        {"largest_lhs": largest, "contained": contained},
        "enumeration of the vertices of the three polytopes",
    )

    from piecewise_linear import BREAKPOINTS, f

    values = []
    for charge in (0, 1.5):
        best = math.inf
        for low, high in zip(BREAKPOINTS, BREAKPOINTS[1:]):
            fee = charge if 3 <= low <= 9 else 0
            for x in {max(low, 1.0), high, 6.0} if low <= 6 <= high else {max(low, 1.0), high}:
                if low <= x <= high:
                    share = (x - low) / (high - low)
                    best = min(best, (1 - share) * f(low) + share * f(high) + 0.4 * abs(x - 6) + fee)
        values.append(best)
    record(
        "piecewise_linear",
        "JLee.4.50.pdf, Section 8.2.3 and Exercise 8.5",
        "derived",
        {"objective": values[0], "original_mip": values, "alternative_mip": values, "alternative_rmip": values},
        "minimum over the breakpoints and x = 1, 6 of every interval; the alternative relaxation is tight",
    )

    out = {}
    for name, (m1, m2) in {"tight": (18, 17), "loose": (25, 25)}.items():
        out[name] = {"objective": 1.2, "x": 5.0, "relaxed_y_at_3.5": [1.5 / m1, 1 - 1.5 / m2]}
    record(
        "example_8_15",
        "JLee.4.50.pdf, Example 8.15",
        "derived",
        out,
        "closed form: (3.5 - 2) / M1 <= y <= 1 - (5 - 3.5) / M2",
    )
    record(
        "example_8_17",
        "JLee.4.50.pdf, Examples 8.16 and 8.17",
        "published",
        {"example_8_16": {"integer": 0, "relaxation": 50}, "example_8_17": {"integer": 1, "relaxation": 7.5}},
        "stated in the examples: 0 and k (here k = 50), 1 and m/2 (here m = 15)",
    )

    from assignment import WEIGHTS
    from konig import EDGES
    from staffing import COST, REQUIRED, SHIFTS

    rows, cols = linear_sum_assignment(WEIGHTS)
    record(
        "assignment",
        "JLee.4.50.pdf, Corollary 8.11",
        "derived",
        {"objective": int(np.array(WEIGHTS)[rows, cols].sum()), "integral": True},
        "scipy linear_sum_assignment",
    )
    graph = nx.Graph((a, b) for a, bs in EDGES.items() for b in bs)
    size = len(nx.bipartite.maximum_matching(graph, top_nodes=list(EDGES))) // 2
    record(
        "konig",
        "JLee.4.50.pdf, Corollary 8.12",
        "derived",
        {"matching": size, "cover": size},
        "networkx maximum matching",
    )
    A = np.array([[float(a <= t < b) for a, b in SHIFTS] for t in range(len(REQUIRED))])
    record(
        "staffing",
        "JLee.4.50.pdf, Section 8.1.1",
        "derived",
        {"objective": mip([COST[b - a] for a, b in SHIFTS], A, REQUIRED, np.inf), "integral": True},
        "HiGHS integer program",
    )

    data = json.loads((ROOT / "data" / "ufl.json").read_text())
    small = {k: np.array(v[:150] if k in ("cPx", "cPy", "demand") else v[:10]) for k, v in data.items()}
    c = small["demand"] * np.hypot(small["fPx"][:, None] - small["cPx"], small["fPy"][:, None] - small["cPy"])
    best = min(
        small["f"][list(s)].sum() + c[list(s)].min(axis=0).sum()
        for size in range(1, 11)
        for s in combinations(range(10), size)
    )
    weak = float((c + small["f"][:, None] / 150).min(axis=0).sum())  # y_i = sum_j x_ij / n at the optimum
    strong = np.zeros((1500, 1510))
    strong[:, 10:] = np.eye(1500)
    strong[np.arange(1500), np.repeat(np.arange(10), 150)] = -1
    serve = np.hstack([np.zeros((150, 10)), np.tile(np.eye(150), 10)])
    relaxation = lp(np.r_[small["f"], c.ravel()], A_ub=strong, b_ub=np.zeros(1500), A_eq=serve, b_eq=np.ones(150))
    saved = json.loads((FOLDER / "UFL.ipynb").read_text())
    text = "".join("".join(o.get("text", [])) for cell in saved["cells"] for o in cell.get("outputs", []))
    published = float(re.search(r"Strong model: optimal value = ([\d.]+)", text).group(1))
    record(
        "ufl",
        "UFL.ipynb",
        "published",
        {
            "objective": published,
            "small_weak": float(best),
            "small_strong": float(best),
            "small_weak_relaxation": weak,
            "small_strong_relaxation": relaxation,
        },
        "objective: saved output of the notebook (4 decimals). Small instance: enumeration of all sets of facilities, "
        "closed form of the weak relaxation and HiGHS for the strong one",
    )


def polytopes():
    ns = run(FOLDER, "Disjunctive")
    from _disjunction import EXAMPLES, HULLS, big_m_model

    out = {}
    for name, sets in EXAMPLES.items():
        ns["dd"] = len(sets["P"][0]) - 1
        P, VP = ns["polytope"](sets["P"])
        Q, VQ = ns["polytope"](sets["Q"])
        H, _ = ns["hull"](VP, VQ)
        assert sorted(map(list, H)) == sorted(HULLS[name])
        MP, MQ = ns["optimal_bigM"](P, Q), ns["optimal_bigM"](Q, P)
        rows = ns["bigM_model"](P, Q, MP, MQ)
        lhs = [float(ns["minimize_over"](rows, h)[0]) for h in HULLS[name]]
        out[name] = {"M_P": floats(MP), "M_Q": floats(MQ), "minima": lhs, "not_implied": sum(v < 0 for v in lhs)}
        if name == "d=3":
            pairs = {}
            for key, base, vertices in (("P", sets["P"], VQ), ("Q", sets["Q"], VP)):
                lifted = base + [[u + v for u, v in zip(r, s)] for r, s in combinations(base, 2)]
                pairs[key] = (
                    lifted,
                    [float(max(-r[0] - sum(a * x for a, x in zip(r[1:], v)) for v in vertices)) for r in lifted],
                )
            rows = big_m_model(pairs["P"][0], pairs["Q"][0], pairs["P"][1], pairs["Q"][1])
            lhs = [float(ns["minimize_over"](rows, h)[0]) for h in HULLS[name]]
            record(
                "exercise_8_6",
                "JLee.4.50.pdf, Exercise 8.6 d",
                "derived",
                {"M_P": pairs["P"][1], "M_Q": pairs["Q"][1], "minima": lhs, "not_implied": sum(v < 0 for v in lhs)},
                "M from the vertices of the other polytope, minima with cddlib",
            )
    record("disjunctive", "Disjunctive.ipynb", "executed", out)

    ns = run(FOLDER, "BQP")
    from bqp import CLASSES, LINEAR, QUADRATIC, padded

    inequalities = {str(n): ns["bqp_inequalities"](n) for n in (2, 3, 4, 5)}
    printed = [tuple(h) for h, _ in ns["classes"](inequalities["5"], 5, switching=True)]
    listed = [padded(cls, 5) for cls in CLASSES]

    def canonical(a, b, c):
        return min(ns["permute"]((*a.values(), *b.values(), c), 5, s) for s in permutations(range(5)))

    shown = {min(ns["permute"](h, 5, s) for s in permutations(range(5))) for h in printed}
    assert {canonical(*row) for row in listed} == shown
    points = [np.array(p) for p in ns["bqp_points"](5)]
    quadratic = np.array([*LINEAR.values(), *(QUADRATIC[p] for p in combinations(range(1, 6), 2))])
    basic = np.zeros((30, 15))
    rhs = np.zeros(30)
    for k, (i, j) in enumerate(combinations(range(5), 2)):
        basic[3 * k, [i, 5 + k]] = -1, 1
        basic[3 * k + 1, [j, 5 + k]] = -1, 1
        basic[3 * k + 2, [i, j, 5 + k]] = 1, 1, -1
        rhs[3 * k + 2] = 1
    relaxed = [
        -lp(-np.array([*a.values(), *b.values()], dtype=float), A_ub=basic, b_ub=rhs, bounds=(0, 1))
        for a, b, _ in listed
    ]
    best = float(max(quadratic @ p for p in points))
    record(
        "bqp",
        "BQP.ipynb",
        "executed",
        {
            "inequalities": {k: len(v) for k, v in inequalities.items()},
            "class_maximum": [cls[3] for cls in CLASSES],
            "class_maximum_relaxed": relaxed,
            "quadratic_binary": best,
            "quadratic_basic_lp": -lp(-quadratic.astype(float), A_ub=basic, b_ub=rhs, bounds=(0, 1)),
            "quadratic_hull_lp": best,
        },
        "counts and right-hand sides from the notebook; relaxations with HiGHS, quadratic optimum by enumeration",
    )


_instances.main(FOLDER)
notebooks()
subgradient()
cutting_stock()
pivots()
gomory()
simplex_exercises()
modeling_exercises()
integer_models()
polytopes()
(ROOT / "oracle" / "expected.json").write_text(json.dumps(dict(sorted(CASES.items())), indent=2) + "\n")
