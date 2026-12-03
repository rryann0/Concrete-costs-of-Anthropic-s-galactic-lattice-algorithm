"""
Where does the galactic cost come from? Cost layers for Paper 1's method (Theorem 14.1 / Approx),
applied to the rank-(k) filtration query of Theorem C (k = d + m + 1, U of rank delta = 2k over O_N,
N = n/2). In every layer the cost counted is writing ONE Gram matrix (R x R) of the Weyl module
L_{m,k} = L_{m omega_k}(U) over Z, R = N * dim V_{(m^k)}(GL_{2k}) (exact Weyl dimension formula),
so log2(steps) >= 2 log2 R.

  L0  As proven: m = D with D >= Theta^22, Theta >= 2^{delta^2} a0, a0 >= 6 Theta0(N)^4
      (Remark 23.9, Definitions 17.7 and 22.2, Theorem 14.1). The bootstrap's sampling instance.
  L1a The certificate the method outputs, if finding it needed nothing larger:
      m = m# = delta^2 ln(2 delta N / eta) / eta  (Theorem 14.1(b) with its constant C = 1),
      eta = 1/N (the precision Theorem A uses to determine the whole filtration).
  L1b Same, eta = 1 (the largest Theorem 14.1 allows; it then still returns every term whose
      slope gap exceeds 3/8).
  L2  The smallest certificate exponent the paper's verifier accepts: m = delta^2 (Prop. 24.1(a)).
      Certificates need forms on L_{m,g} for every 0 < g < delta (Definition 15.13), g = k included.
"""
import math, sys
sys.path.insert(0, "/home/claude/crossover")
from crossover_v2 import ML_KEM, family_q, primal_beta

def log2_weyl_rect(m_log2, g, delta, m_exact=None):
    """log2 dim of the GL_delta Weyl module of shape (m^g): prod_{i<=g<j} (m + j - i)/(j - i).
    If m_exact is None, m is astronomically large and (m + j - i) ~ m."""
    s = 0.0
    for i in range(1, g + 1):
        for j in range(g + 1, delta + 1):
            if m_exact is None:
                s += m_log2 - math.log2(j - i)
            else:
                s += math.log2(m_exact + j - i) - math.log2(j - i)
    return s

def theta0(N): return 17 * N * math.sqrt(math.log(2 * N * N))

def layer_cost(layer, n, k):
    N, delta = n // 2, 2 * k
    if layer == "L0":
        log2_a0 = math.log2(6) + 4 * math.log2(theta0(N))
        log2_D = 22 * (delta * delta + log2_a0)
        r = log2_weyl_rect(log2_D, k, delta)
        m_desc = f"2^{log2_D:.0f}"
    else:
        if layer == "L1a": eta = 1 / N
        elif layer == "L1b": eta = 1.0
        if layer in ("L1a", "L1b"):
            m = math.ceil(delta * delta * math.log(2 * delta * N / eta) / eta)
        else:  # L2
            m = delta * delta
        r = log2_weyl_rect(None, k, delta, m_exact=m)
        m_desc = str(m)
    return 2 * (math.log2(N) + r), m_desc

if __name__ == "__main__":
    layers = ("L0", "L1a", "L1b", "L2")
    for name, (d, eta1) in ML_KEM.items():
        k = 2 * d + 1
        print(f"{name}: filtration query rank k = {k}, delta = {2*k}")
        print(f"  {'n':>6} {'qBKZ':>9}  " + "  ".join(f"{L:>16}" for L in layers))
        front = {L: None for L in layers}
        bkz = {}
        for a in range(8, 23):
            n = 2 ** a
            qb = 0.265 * primal_beta(n, d, eta1, family_q(n))
            bkz[a] = qb
            cells = []
            for L in layers:
                c, mdesc = layer_cost(L, n, k)
                if front[L] is None and c < qb: front[L] = a
                cells.append(f"{c:>9.0f} (m={mdesc})" if a == 8 else f"{c:>16.0f}")
            if a <= 12 or a % 2 == 0:
                print(f"  2^{a:<4} {qb:>9.0f}  " + "  ".join(f"{x:>16}" for x in cells))
        print("  frontier: " + ", ".join(f"{L} 2^{front[L]}" for L in layers))
        print()
