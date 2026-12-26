"""Big-M liftings of sums of pairs of inequalities describe the hull in the example with d = 3 (Exercise 8.6 d).

In addition to the inequalities of P and Q, the sum of every pair of inequalities of P, and of Q, is lifted with its
smallest M. Then every inequality of the convex hull C is implied by the model.
"""

from itertools import combinations

from _disjunction import EXAMPLES, HULLS, Minimizer, big_m_model, smallest_big_m


def with_pairs(rows):
    return rows + [[u + v for u, v in zip(r, s)] for r, s in combinations(rows, 2)]


def solve():
    P, Q = (with_pairs(EXAMPLES["d=3"][k]) for k in "PQ")
    MP, MQ = smallest_big_m(P, Q), smallest_big_m(Q, P)
    minimum = Minimizer(big_m_model(P, Q, MP, MQ))
    lhs = [minimum(row) for row in HULLS["d=3"]]
    return {"M_P": MP, "M_Q": MQ, "minima": lhs, "not_implied": sum(v < -1e-7 for v in lhs)}


if __name__ == "__main__":
    print(solve())
