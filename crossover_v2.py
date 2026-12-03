"""
Crossover analysis, v2: Anthropic's quasi-polynomial quantum Module-LWE algorithm
(Paper 1, "Galactic quasi-polynomial quantum algorithms for integral and module lattices",
anthropics/formal-math, lattices/) vs. lattice reduction, for the ML-KEM key families.

Model of the families (Paper 1, Section 12.5; Lean: PaperDetails/P01/Families.lean, `kemKey`):
  n = 2^a >= 256, rank d = m (square system, the public key t = A s + e),
  q prime with q >= 13 n (we take the smallest such prime; n = 256 gives the standard's q = 3329),
  s and e with independent centered-binomial CBD(eta1) coefficients.

Three quantities per ring degree n:

1. GALACTIC COST, a lower bound on the number of steps (paper's model: bit operations).
   Theorem C always asks one filtration query of rank k+1 = d+m+1 at ring degree n
   (Construction 11.13, h = 0). For a module lattice of rank k over Z[x]/(x^n+1), with
   delta = 2k and N = n/2, Remark 23.9 gives
       D >= M >= e^{c_Q} = Theta^22,   Theta >= 2^{delta^2} a0,
   and every terminating second stage calls the sampling oracle on an instance of rank
       R = N rk L_{D,k} > (D / (2k))^{k^2}.
   v1 used a0 >= (17N)^4, as in the remark. v2 uses the exact definitions:
       a0 ≃ C_a Theta0(N)^4 with C_a >= 6           (Definition 17.7; "≃" means >= its argument)
       Theta0(N) = 17 N sqrt(ln(2 N^2))             (Theorem 14.1 with (19.2))
   A sampling instance contains the Gram matrix b in Z^{R x R} (Definition 9.5), so writing
   one instance takes at least R^2 steps:  log2(steps) >= 2 log2 R.          [v1: log2 R]

2. BASELINE: primal uSVP, core-SVP (ADPS16), as in the ML-KEM specification:
   2^{0.292 beta} classical, 2^{0.265 beta} quantum.

3. APPLICABILITY of Theorem C (when its success guarantee holds), from the Lean statement
   (PaperDefs/P01/PartTwo.lean):
     (Large modulus)  theta_q * (10 (ln n + 2))^k <= (q/omega)^{dm/k}
     (Small ratio)    sigma/q <= q^{-d/k} / (2^eta * gamma0 * sqrt(k n)),  gamma0 > 1, 0 < eta <= 1
     failure prob.    12 (3/2)^k ln(2q) e^{-eta n/5} + exp(-eta^2 k n / B0^4) + p0
   with k = d+m, omega = 1, sigma = sqrt(eta1/2), B0 = eta1/sigma (so p0 = 0), and
   theta_q = 2^{1/f}, f = order of q mod 2n (qR is a product of n/f distinct primes).
   We call n "applicable" if both conditions can hold and the failure bound is < 1/2.
"""
import math

ML_KEM = {"ML-KEM-512": (2, 3), "ML-KEM-768": (3, 2), "ML-KEM-1024": (4, 2)}  # (d, eta1)

# ---------------------------------------------------------------- number theory
def is_prime(x):
    if x < 2: return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if x % p == 0: return x == p
    d, s = x - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        y = pow(a, d, x)
        if y in (1, x - 1): continue
        for _ in range(s - 1):
            y = y * y % x
            if y == x - 1: break
        else: return False
    return True

def family_q(n):
    q = 13 * n
    while not is_prime(q): q += 1
    return q

def order_mod_pow2(q, M):
    """multiplicative order of odd q modulo M = 2^e (a power of two)"""
    f, y = 1, q % M
    while y != 1:
        y = y * y % M
        f *= 2
    return f

# ---------------------------------------------------------------- baseline
def log2_delta(beta):
    return math.log2(((math.pi * beta) ** (1 / beta)) * beta / (2 * math.pi * math.e)) / (2 * (beta - 1))

def primal_beta(n, d, eta, q):
    sigma, lq, dim_s = math.sqrt(eta / 2), math.log2(q), d * n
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

# ---------------------------------------------------------------- galactic lower bounds
def log2_rank_v1(n, k):
    N = n // 2
    log2_D = 88 * k * k + 88 * math.log2(17 * N)
    return k * k * (log2_D - math.log2(2 * k))

def log2_rank_v2(n, k):
    N = n // 2
    delta = 2 * k
    log2_theta0 = math.log2(17 * N) + 0.5 * math.log2(math.log(2 * N * N))
    log2_a0 = math.log2(6) + 4 * log2_theta0
    log2_D = 22 * (delta * delta + log2_a0)
    return k * k * (log2_D - math.log2(2 * k))

def galactic_v1(n, k): return log2_rank_v1(n, k)          # steps >= R
def galactic_v2(n, k): return 2 * log2_rank_v2(n, k)      # steps >= R^2

# ---------------------------------------------------------------- applicability of Theorem C
def applicability(n, d, eta1, q):
    m, k = d, 2 * d
    sigma = math.sqrt(eta1 / 2)
    B0 = eta1 / sigma
    f = order_mod_pow2(q, 2 * n)
    theta_q = 2 ** (1 / f)
    t0 = 10 * (math.log(n) + 2)
    # (Large modulus), in logs
    large_lhs = math.log(theta_q) + k * math.log(t0)
    large_rhs = (d * m / k) * math.log(q)
    large_ok = large_lhs <= large_rhs
    # (Small ratio): 2^eta * gamma0 <= rho
    rho = q ** (m / k) / (sigma * math.sqrt(k * n))
    if rho <= 1:
        return large_ok, False, float("inf"), large_rhs - large_lhs
    eta = min(1.0, math.log2(rho))  # failure bound decreases in eta; take its supremum
    fail = (12 * 1.5 ** k * math.log(2 * q) * math.exp(-eta * n / 5)
            + math.exp(-eta * eta * k * n / B0 ** 4))
    return large_ok, fail < 0.5, fail, large_rhs - large_lhs

# ---------------------------------------------------------------- main
if __name__ == "__main__":
    print("Validation at n = 256 (ML-KEM spec core-SVP: 118 / 182 / 256 classical):")
    for name, (d, eta) in ML_KEM.items():
        b = primal_beta(256, d, eta, 3329)
        print(f"  {name}: beta = {b}, classical 2^{0.292*b:.0f}, quantum 2^{0.265*b:.0f}")
    print()
    summary = {}
    for name, (d, eta) in ML_KEM.items():
        k = 2 * d + 1
        print(f"{name}: d = m = {d}, eta1 = {eta}, filtration query rank k+1 = {k}")
        print(f"  {'n':>6} {'q':>12} {'qBKZ':>11} {'gal v1':>9} {'gal v2':>9}"
              f" {'LargeMod':>8} {'margin(ln)':>10} {'fail<1/2':>8}")
        s = {"v1": None, "v2": None, "app": None}
        for a in range(8, 33):
            n = 2 ** a
            q = family_q(n)
            b = primal_beta(n, d, eta, q)
            qb = 0.265 * b
            g1, g2 = galactic_v1(n, k), galactic_v2(n, k)
            lm, pr, fail, margin = applicability(n, d, eta, q)
            if s["v1"] is None and g1 < qb: s["v1"] = a
            if s["v2"] is None and g2 < qb: s["v2"] = a
            if s["app"] is None and lm and pr: s["app"] = a
            print(f"  2^{a:<4} {q:>12} {qb:>11.0f} {g1:>9.0f} {g2:>9.0f}"
                  f" {str(lm):>8} {margin:>10.2f} {str(pr):>8}")
        summary[name] = s
        print()
    print("Summary (n = 2^a; deployed n = 2^8):")
    print(f"  {'':12} {'cost crossover v1':>18} {'cost crossover v2':>18} {'Thm C applies':>14} {'both':>6}")
    for name, s in summary.items():
        both = max(s["v2"], s["app"])
        print(f"  {name:12} {'2^'+str(s['v1']):>18} {'2^'+str(s['v2']):>18} {'2^'+str(s['app']):>14} {'2^'+str(both):>6}")
