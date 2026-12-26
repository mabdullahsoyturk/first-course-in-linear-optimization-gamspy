# A First Course in Linear Optimization in GAMSPy

GAMSPy versions of the models in Jon Lee, *A First Course in Linear Optimization*
(Fourth Edition, Version 4.50, ReEx Press): the 15 Jupyter notebooks that
accompany the book, its worked examples, and the exercises that ask for a
concrete model or algorithm.

Adapted from [jon77lee/JLee_LinearOptimizationBook](https://github.com/jon77lee/JLee_LinearOptimizationBook)
at commit `810b1253596262365abfba03888f42b8038eb05f` (`JLee.4.50.pdf` and
`JLee.4.50.software.zip`). This is an independent adaptation, not affiliated
with the author.

## Usage

```sh
uv sync
uv run python models/production.py   # run one model
uv run pytest -n auto                # compare every model with its reference value
```

All models run with the solvers bundled with GAMSPy (CPLEX). `ufl` has 304,000
rows and needs a full or academic GAMSPy license. `decomp` and `exercise_7_6`
solve several hundred small LPs and take a minute or more.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares
them with `oracle/expected.json`. The kind of reference is given in the table:

- executed: value computed by the author's notebook, run with gurobipy, sympy and cddlib
- published: value printed in the book or in the saved output of a notebook
- derived: the source gives no value; the reference comes from an independent
  calculation (closed form, enumeration, HiGHS, scipy, networkx or Gurobi)

```sh
unzip JLee.4.50.software.zip -d notebooks
uv run --group oracle python oracle/run_reference.py notebooks
```

Random instances were drawn with the code and seeds of the notebooks and stored
in `data/`. Column generation and subgradient paths depend on which optimal
solution a solver returns; quantities that are not unique are not compared.
The facility location notebook exceeds the size limit of the free Gurobi
license, so its value is taken from the saved output.

The pivoting notebooks work with exact fractions and only use linear algebra.
Here GAMSPy finds the optimal bases, and the pivots and cuts are computed with
NumPy in `models/_pivot_tools.py`.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [assignment](models/assignment.py) | Minimum-weight perfect matching in a bipartite graph as an LP (Corollary 8.11), with made-up weights. | `JLee.4.50.pdf, Corollary 8.11` | derived |
| [bqp](models/bqp.py) | Inequalities for products of binary variables: the Boolean quadric polytope (BQP.ipynb, Exercise 8.7). | `BQP.ipynb` | executed |
| [branch_and_bound](models/branch_and_bound.py) | Branch and bound with GAMSPy solving the relaxations (Section 8.4), on Examples 8.24 and 8.33. | `JLee.4.50.pdf, Section 8.4` | derived |
| [circle](models/circle.py) | Hoffman's circle: the cone behind a cycling simplex algorithm (Circle.ipynb, Section 6.1.3). | `Circle.ipynb` | derived |
| [csp](models/csp.py) | Cutting stock by column generation, then an integer program over the generated patterns (CSP.ipynb, Section 7.3). | `CSP.ipynb` | executed |
| [decomp](models/decomp.py) | Dantzig-Wolfe decomposition in two phases (Decomp.ipynb, Section 7.1). | `Decomp.ipynb` | executed |
| [disjunctive](models/disjunctive.py) | Smallest big-M values for a disjunction of two polytopes, and how tight the model is (Disjunctive.ipynb). | `Disjunctive.ipynb` | executed |
| [example_8_15](models/example_8_15.py) | Modeling a disjunction of two intervals with the smallest and with larger big-M values (Example 8.15). | `JLee.4.50.pdf, Example 8.15` | derived |
| [example_8_17](models/example_8_17.py) | Two integer programs whose LP relaxations are misleading (Examples 8.16 and 8.17). | `JLee.4.50.pdf, Examples 8.16 and 8.17` | published |
| [exercise_1_7](models/exercise_1_7.py) | A matrix-style LP, its dual, its standard form and the dual of the standard form (Exercise 1.7). | `JLee.4.50.pdf, Exercise 1.7` | executed |
| [exercise_2_1](models/exercise_2_1.py) | Dual of the production problem: cheapest resource prices that make every activity unprofitable (Exercise 2.1). | `JLee.4.50.pdf, Exercise 2.1` | derived |
| [exercise_2_2](models/exercise_2_2.py) | Sparse solutions of linear equations by 1-norm minimization (Exercise 2.2, Section 2.2). | `JLee.4.50.pdf, Exercise 2.2` | derived |
| [exercise_2_3](models/exercise_2_3.py) | Matching blood supply and demand of the types O, A, B and AB (Exercise 2.3). | `JLee.4.50.pdf, Exercise 2.3` | derived |
| [exercise_2_4](models/exercise_2_4.py) | Blending ingredients into products with limits on the fractions (Exercise 2.4), with made-up data. | `JLee.4.50.pdf, Exercise 2.4` | derived |
| [exercise_2_5](models/exercise_2_5.py) | Task scheduling with precedences: earliest possible end of a project (Exercise 2.5), with made-up data. | `JLee.4.50.pdf, Exercise 2.5` | derived |
| [exercise_2_6](models/exercise_2_6.py) | Multi-period investment that maximizes the cash after the last period (Exercise 2.6), with made-up data. | `JLee.4.50.pdf, Exercise 2.6` | derived |
| [exercise_3_5](models/exercise_3_5.py) | Every extreme point is the unique optimum of some objective (Exercises 3.4 and 3.5 c). | `JLee.4.50.pdf, Exercises 3.4 and 3.5` | derived |
| [exercise_4_1](models/exercise_4_1.py) | Two-phase simplex algorithm written with the pivot tools (Exercise 4.1). | `JLee.4.50.pdf, Exercise 4.1` | derived |
| [exercise_4_4](models/exercise_4_4.py) | A cycle of the worry-free simplex algorithm on Hoffman's circle (Exercise 4.4). | `JLee.4.50.pdf, Exercise 4.4` | derived |
| [exercise_4_5](models/exercise_4_5.py) | Perturbation of the right-hand side stops the cycle on Hoffman's circle (Exercise 4.5). | `pivot_tools.ipynb` | executed |
| [exercise_6_2](models/exercise_6_2.py) | Optimal value as a function of one right-hand side (Exercise 6.2), for the production problem. | `JLee.4.50.pdf, Exercise 6.2` | derived |
| [exercise_6_6](models/exercise_6_6.py) | Ranging the objective coefficients of the pivot example (Exercise 6.6 c). | `JLee.4.50.pdf, Exercise 6.6` | derived |
| [exercise_6_7](models/exercise_6_7.py) | Degeneracy and kinks of the optimal value function (Exercise 6.7). | `JLee.4.50.pdf, Exercise 6.7` | derived |
| [exercise_7_6](models/exercise_7_6.py) | Feasibility cuts in subgradient optimization, started at y = 0 where the subproblem is unbounded (Exercise 7.6 d). | `SubgradProj.ipynb` | executed |
| [exercise_7_8](models/exercise_7_8.py) | Cutting stock over all patterns, and with as few different patterns as possible (Exercise 7.8). | `JLee.4.50.pdf, Exercise 7.8` | derived |
| [exercise_7_9](models/exercise_7_9.py) | Cutting stock by column generation when the machine has K blades (Exercise 7.9). | `JLee.4.50.pdf, Exercise 7.9` | derived |
| [exercise_8_1](models/exercise_8_1.py) | Dual of task scheduling: a longest path from the start to the end task (Exercise 8.1). | `JLee.4.50.pdf, Exercise 8.1` | derived |
| [exercise_8_10](models/exercise_8_10.py) | Pure-integer programs in dual form solved with Gomory cuts (Exercise 8.10), small made-up examples. | `JLee.4.50.pdf, Exercise 8.10` | derived |
| [exercise_8_11](models/exercise_8_11.py) | Finite Gomory algorithm on Example 8.24, with pure and with mixed-integer cuts (Exercise 8.11, Section 8.5.3). | `pivot_tools.ipynb` | executed |
| [exercise_8_12](models/exercise_8_12.py) | Pure, mixed-integer and strengthened mixed-integer Gomory cuts on Example 8.24 (Exercise 8.12 f). | `JLee.4.50.pdf, Exercise 8.12` | derived |
| [exercise_8_3](models/exercise_8_3.py) | Comparing three formulations of the vertex packings of a small graph (Exercise 8.3). | `JLee.4.50.pdf, Exercise 8.3` | derived |
| [exercise_8_6](models/exercise_8_6.py) | Big-M liftings of sums of pairs of inequalities describe the hull in the example with d = 3 (Exercise 8.6 d). | `JLee.4.50.pdf, Exercise 8.6 d` | derived |
| [konig](models/konig.py) | Largest matching and smallest vertex cover of a bipartite graph (Corollary 8.12), with a made-up graph. | `JLee.4.50.pdf, Corollary 8.12` | derived |
| [matrix_lp](models/matrix_lp.py) | Matrix-style LP with inequality and equality blocks, and its dual solution (MatrixLP.ipynb). | `MatrixLP.ipynb` | executed |
| [mixed_gomory_example_1](models/mixed_gomory_example_1.py) | Gomory mixed-integer cuts, only y1 must be integer (mixed_gomory_example_1.ipynb, Example 8.33). | `mixed_gomory_example_1.ipynb` | executed |
| [multi_commodity_flow_1](models/multi_commodity_flow_1.py) | Single-commodity min-cost network flow with an integer optimal flow (Multi-commodityFlow.ipynb, Example 2.1). | `Multi-commodityFlow.ipynb` | executed |
| [multi_commodity_flow_2](models/multi_commodity_flow_2.py) | Two-commodity network flow whose LP optimum is fractional (Multi-commodityFlow.ipynb, Example 8.8). | `Multi-commodityFlow.ipynb` | executed |
| [piecewise_linear](models/piecewise_linear.py) | Piecewise-linear approximation with an adjacency condition (Section 8.2.3), two formulations (Exercise 8.5). | `JLee.4.50.pdf, Section 8.2.3 and Exercise 8.5` | derived |
| [pivot_example](models/pivot_example.py) | Simplex pivots from a given basis to the optimal one (pivot_example.ipynb, Examples 3.1, 4.4 and 4.8). | `pivot_example.ipynb` | executed |
| [production](models/production.py) | Production planning LP with duals, slacks and sensitivity ranges (Production.ipynb, Section 2.1). | `Production.ipynb` | executed |
| [pure_gomory_example_1](models/pure_gomory_example_1.py) | Gomory cutting planes for a pure-integer problem in dual form (pure_gomory_example_1.ipynb, Example 8.24). | `pure_gomory_example_1.ipynb` | executed |
| [pure_gomory_example_2](models/pure_gomory_example_2.py) | Gomory cuts on an example where rounding is useless (pure_gomory_example_2.ipynb, Example 8.16, Exercise 8.9). | `pure_gomory_example_2.ipynb` | executed |
| [staffing](models/staffing.py) | Staffing with shifts of consecutive periods (Section 8.1.1), with made-up data. | `JLee.4.50.pdf, Section 8.1.1` | derived |
| [subgrad_proj](models/subgrad_proj.py) | Projected subgradient optimization with three Polyak targets (SubgradProj.ipynb, Section 7.2). | `SubgradProj.ipynb` | executed |
| [subgrad_proj_figure_7_4](models/subgrad_proj_figure_7_4.py) | Subgradient optimization with harmonic and Polyak steps, relaxed inequalities (SubgradProj.ipynb, Figure 7.4). | `SubgradProj.ipynb` | executed |
| [subgrad_proj_figure_7_5](models/subgrad_proj_figure_7_5.py) | Subgradient optimization with harmonic and Polyak steps, relaxed equations (SubgradProj.ipynb, Figure 7.5). | `SubgradProj.ipynb` | executed |
| [ufl](models/ufl.py) | Uncapacitated facility location with weak and strong forcing constraints (UFL.ipynb, Section 8.2.2). | `UFL.ipynb` | published |

## Not translated

- Pivot plots of `pivot_tools.ipynb` and the 3D plot of `Circle.ipynb`: graphics, no model.
- Convex hull, vertex and volume computations of `Disjunctive.ipynb` and `BQP.ipynb`:
  polyhedral computations without optimization. The resulting inequalities are given as data.
- Exercises 1.1-1.6, 3.2, 3.3, 3.6, 4.2, 4.3, 5.1, 5.2, 5.4-5.8, 6.3-6.5, 7.1-7.5, 7.7, 7.10,
  8.2, 8.8, 8.9 and parts of 3.4, 3.5, 6.6, 6.7, 8.6, 8.7 and 8.12: proofs, derivations or open
  questions without a concrete model to solve.
- Exercises 3.1, 5.3 and 6.1: answered by `pivot_example` and `production`.

## License

*A First Course in Linear Optimization* by Jon Lee is licensed under
[CC BY 3.0](http://creativecommons.org/licenses/by/3.0/). Changes were made: the
models were rewritten in GAMSPy, and some exercises were given example data.
The notebooks are also available under the MIT license; the notice is kept in
[LICENSE](LICENSE).
