"""Data of Hoffman's circle: a degenerate LP on which the simplex algorithm can cycle (Exercise 4.4)."""

import math


def circle(k=5):
    """Matrix A (2 x 2k), right-hand side 0 and costs c."""
    theta = 2 * math.pi / k
    gamma = 0.5 * math.tan(theta / 2)
    columns = []
    for turn in range(k):
        cos, sin = math.cos(turn * theta), math.sin(turn * theta)
        columns += [(cos, sin), (-gamma * sin, gamma * cos)]
    costs = [1 - a1 - a2 / gamma for a1, a2 in columns]
    return [[a[0] for a in columns], [a[1] for a in columns]], [0.0, 0.0], costs


def cycle(k=5):
    """The bases (1,2), (3,2), (3,4), ..., (1,2k), (1,2), numbered from zero."""
    bases = [(0, 1)]
    for step in range(1, 2 * k + 1):
        previous = bases[-1]
        new = (step + 1) % (2 * k)
        bases.append((new, previous[1]) if step % 2 else (previous[0], new))
    return bases
