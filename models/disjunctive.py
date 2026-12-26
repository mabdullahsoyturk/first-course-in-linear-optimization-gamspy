"""Smallest big-M values for a disjunction of two polytopes, and how tight the model is (Disjunctive.ipynb).

One LP gives the smallest M of each inequality. The convex hull C itself is not computed here: its inequalities, found
with cddlib in the notebook, are taken as data and each left-hand side is minimized over the big-M model. A negative
minimum means that the big-M model is weaker than C. For d = 2 there is none, for d = 3 there are six. The volumes that
the notebook also compares are not computed.
"""

from _disjunction import EXAMPLES, HULLS, Minimizer, big_m_model, smallest_big_m


def solve():
    out = {}
    for name, polytopes in EXAMPLES.items():
        P, Q = polytopes["P"], polytopes["Q"]
        MP, MQ = smallest_big_m(P, Q), smallest_big_m(Q, P)
        minimum = Minimizer(big_m_model(P, Q, MP, MQ))
        lhs = [minimum(row) for row in HULLS[name]]
        out[name] = {"M_P": MP, "M_Q": MQ, "minima": lhs, "not_implied": sum(v < -1e-7 for v in lhs)}
    return out


if __name__ == "__main__":
    print(solve())
