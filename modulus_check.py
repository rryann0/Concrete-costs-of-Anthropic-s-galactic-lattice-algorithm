"""
Does the modulus matter for square, equal-width instances? For rank d at the first degree not excluded and one
step below, take sigma at the edge of (Small ratio) and recompute the primal core-SVP cost for moduli
from the least admissible prime up to 2^n (all in log space; eta recomputed for each modulus so the
failure bound of Theorem C stays below 1/2). Compares each cost exponent with the all-forms floor of bounds_v5.
"""
import math, sys
import frontier as glob
from bounds_v4 import hardest_qbkz
from bounds_v5 import floor_total

CROSS = {1: 21, 2: 22, 3: 23, 4: 24}   # first degrees not excluded (bounds_v5)
for d, ax in CROSS.items():
    for a in (ax - 1, ax):
        n = 2 ** a
        q0 = glob.least_large_modulus_prime(n, d)
        floor = floor_total(n, 2 * d + 1)
        cells, costs = [], []
        for label, lq in (("q_min", math.log2(q0)), ("2^64", 64), ("2^1000", 1000), ("2^(n/2)", n / 2), ("2^n", n)):
            c, eta = hardest_qbkz(n, d, lq)
            costs.append(c)
            cells.append(f"{label}: {c:.0f}")
        side = {("above" if floor > c else "below") for c in costs}
        spread = 100 * (max(costs) - min(costs)) / min(costs)
        print(f"rank {d}, n = 2^{a}: floor {math.floor(floor)}; qBKZ " + ", ".join(cells)
              + f"; spread {spread:.2f}%; floor is {'/'.join(sorted(side))} at every modulus")
