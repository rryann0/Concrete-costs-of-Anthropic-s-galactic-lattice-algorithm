# Cost layers for Theorem D(b) on rank-2 module lattices (NTRU; k = 2, delta = 4), vs. the primal
# attack on Falcon-shaped NTRU lattices (q = 12289, f, g ~ D_{Z, 1.17 sqrt(q/2n)}; NTRU as LWE with
# secret f, error g, n samples). Layers as in layers.py.
import math, sys
sys.path.insert(0, "/home/claude/crossover")
from layers import layer_cost
from frontier import primal_beta_sigma
q = 12289
print("validation: Falcon key recovery block sizes (compare the Falcon spec's key-recovery estimates)")
for n in (512, 1024):
    s = 1.17 * math.sqrt(q / (2 * n))
    b = primal_beta_sigma(n, 1, s, q)
    print(f"  n={n}: beta={b}, classical 2^{0.292*b:.0f}, quantum 2^{0.265*b:.0f}")
print()
layers = ("L0", "L1a", "L1b", "L2")
print(f"{'n':>6} {'qBKZ':>8} " + " ".join(f"{L:>10}" for L in layers))
front = {L: None for L in layers}
for a in range(9, 22):
    n = 2 ** a
    s = 1.17 * math.sqrt(q / (2 * n))
    qb = 0.265 * primal_beta_sigma(n, 1, s, q)
    row = []
    for L in layers:
        c, _ = layer_cost(L, n, 2)
        row.append(c)
        if front[L] is None and c < qb: front[L] = a
    print(f"2^{a:<4} {qb:>8.0f} " + " ".join(f"{c:>10.0f}" for c in row))
print("frontier: " + ", ".join(f"{L} 2^{front[L]}" for L in layers))
