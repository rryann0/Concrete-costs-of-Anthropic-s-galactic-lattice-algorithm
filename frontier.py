"""
Global frontier: drop the ML-KEM modulus ratio q ~ 13 n. For module rank d (m = d samples, k = 2d,
filtration query rank k+1), ring degree n = 2^a, search the whole range Theorem C allows:
  q  : any prime meeting (Large modulus)   theta_q * (10 (ln n + 2))^k <= q^{d/2}
  sigma (secret = error width, omega = 1): any value meeting (Small ratio)
        sigma <= q^{1/2} / (2^eta * gamma0 * sqrt(k n)),  with eta > 0, gamma0 > 1 chosen so that the
        failure bound 12 (3/2)^k ln(2q) e^{-eta n/5} + exp(-eta^2 k n / B0^4) is < 1/2
        (bounded uniform noise, B0 = sqrt(3), p0 = 0).
Lattice reduction is hardest when q/sigma is smallest, i.e. q as small as allowed and sigma as
large as allowed; we take that instance (and check larger q). The frontier is the least n where
the galactic lower bound (v2: 2 log2 R) is below the quantum core-SVP cost of that hardest instance.
Below the frontier, every instance Theorem C covers is cheaper for lattice reduction than the
galactic algorithm's guaranteed minimum cost.
"""
import math, sys
sys.path.insert(0, "/home/claude/crossover")
from crossover_v2 import is_prime, order_mod_pow2, log2_delta, log2_rank_v2

def primal_beta_sigma(n, d, sigma, q):
    lq, dim_s = math.log2(q), d * n
    def ok(beta):
        ld, lhs = log2_delta(beta), math.log2(sigma) + 0.5 * math.log2(beta)
        step = max(1, dim_s // 200)
        for m in range(step, dim_s + 1, step):
            D = m + dim_s + 1
            if beta > D: continue
            if lhs <= ld * (2 * beta - D - 1) + lq * m / D: return True
        return False
    lo, hi = 50, 2 * dim_s + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid): hi = mid
        else: lo = mid + 1
    return lo

def theta_q(q, n): return 2 ** (1 / order_mod_pow2(q, 2 * n))

def least_large_modulus_prime(n, d):
    k = 2 * d
    t0 = 10 * (math.log(n) + 2)
    q = max(3, int(t0 ** 4) - 10)
    while True:
        if is_prime(q) and math.log(theta_q(q, n)) + k * math.log(t0) <= (d / 2) * math.log(q):
            return q
        q += 1

def eta_needed(n, d, q, B0=math.sqrt(3)):
    """least eta (to 1e-4) with failure bound < 1/2"""
    k = 2 * d
    for i in range(1, 10001):
        eta = i / 10000
        fail = 12 * 1.5 ** k * math.log(2 * q) * math.exp(-eta * n / 5) + math.exp(-eta * eta * k * n / B0 ** 4)
        if fail < 0.5: return eta
    return None

def frontier_row(n, d, q_mult=1.0):
    k, K = 2 * d, 2 * d + 1
    q0 = least_large_modulus_prime(n, d)
    q = q0
    if q_mult > 1:
        q = int(q0 * q_mult)
        while not is_prime(q): q += 1
    eta = eta_needed(n, d, q)
    if eta is None or eta > 1: return None
    sigma = math.sqrt(q) / (2 ** eta * 1.0001 * math.sqrt(k * n))
    b = primal_beta_sigma(n, d, sigma, q)
    return dict(q=q, sigma=sigma, eta=eta, beta=b, qbkz=0.265 * b, gal=2 * log2_rank_v2(n, K))

if __name__ == "__main__":
    for d in (1, 2, 3, 4):
        print(f"rank d = {d} (query rank {2*d+1})")
        print(f"  {'n':>6} {'q_min':>12} {'sigma':>8} {'eta':>7} {'qBKZ':>10} {'galactic>=':>11}")
        found = None
        for a in range(8, 30):
            n = 2 ** a
            r = frontier_row(n, d)
            if r is None:
                print(f"  2^{a:<4} (failure bound not < 1/2 for any eta <= 1)"); continue
            mark = ""
            if found is None and r["gal"] < r["qbkz"]:
                found = a; mark = "  <-- frontier"
            print(f"  2^{a:<4} {r['q']:>12} {r['sigma']:>8.2f} {r['eta']:>7.4f} {r['qbkz']:>10.0f} {r['gal']:>11.0f}{mark}")
            if found is not None and a >= found + 1: break
        # sensitivity: larger moduli at the frontier and one step below it
        for a in (found - 1, found):
            n = 2 ** a
            row = [f"{m}x: {frontier_row(n, d, m)['qbkz']:.0f}" for m in (1, 4, 64, 4096)]
            print(f"  sensitivity at 2^{a}, qBKZ for q = q_min * " + ", ".join(row))
        print()
