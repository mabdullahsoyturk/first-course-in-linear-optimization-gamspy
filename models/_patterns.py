"""Data of the cutting-stock instance and the enumeration of its patterns (Section 7.3, Exercises 7.8 and 7.9)."""

from itertools import product

ROLL = 110
WIDTHS = [70, 40, 55, 25, 35]
DEMANDS = [205, 2321, 143, 1089, 117]


def all_patterns():
    """All nonempty feasible patterns."""
    counts = product(*(range(ROLL // w + 1) for w in WIDTHS))
    return [p for p in counts if 0 < sum(n * w for n, w in zip(p, WIDTHS)) <= ROLL]
