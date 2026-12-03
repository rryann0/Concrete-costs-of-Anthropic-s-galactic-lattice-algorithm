import math, sys
sys.path.insert(0, "/home/claude/crossover")
from frontier import primal_beta_sigma, eta_needed
from crossover_v2 import log2_rank_v2
# one step below each frontier, try q ~ 2^E for large E (sigma at the Small-ratio maximum).
# primality/theta_q only shift log q by tiny amounts, so q is treated as the real number 2^E here.
for d, a in ((1, 17), (2, 18), (3, 19), (4, 20)):
    n, k = 2 ** a, 2 * d
    gal = 2 * log2_rank_v2(n, k + 1)
    out = []
    for E in (30, 40, 64, 128, 256, 1000):
        pass
        lq = E
        eta = 0.01
        log2_sigma = lq / 2 - eta - 0.5 * math.log2(k * n)
        sigma = 2 ** log2_sigma
        # primal_beta_sigma needs q as a number; pass via log by scaling: use q = 2^E as float (E<=1023)
        b = primal_beta_sigma(n, d, sigma, 2.0 ** E)
        out.append(f"2^{E}: {0.265*b:.0f}")
    print(f"d={d}, n=2^{a}: galactic >= {gal:.0f}; qBKZ at q = " + ", ".join(out))
