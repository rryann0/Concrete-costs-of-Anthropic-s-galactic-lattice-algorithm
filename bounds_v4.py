"""
v4: lower bounds for Paper 1's method with every constant as printed (anthropics/formal-math,
lattices/, commit 6bb031d), now using that a0, Theta and M are powers of two.

Top-level filtration query of rank k* -> lattice U of rank delta = 2k* over O_N, N = n/2.
A run of Theorem C or D(b) that returns an answer (not 'failure') has had every filtration query
answered by a non-failing run of Corollary 9.9 (Corollary 9.11), hence a terminating Approx on U
(Theorem A, Construction 24.6), hence at least one completed second stage (A0 >= 1 > A*,
Theorem 17.16; Construction 17.15).

Constants (lower bounds as printed; '≃' = a power of two at least its argument, Convention 17.6):
  a0 ≃ C_a Theta0(N)^4, C_a >= 6           -> log2 a0 >= ceil(log2(6 Theta0(N)^4))      Def. 17.7
  Theta ≃ Delta^{C_Theta}, Theta >= 2^{delta^2} a0  -> log2 Theta >= delta^2 + log2 a0     Def. 22.2
  M a power of two, M >= e^{c_Q} = Theta^22                                               Lemma 16.4
  D = 16 tau M, tau = floor(delta^2 / 4)                                                   Section 16.2

Floors (entries the run writes; Definitions 9.5 and C.2):
  RECT   sampling instance of Remark 23.9: (N dim V_(D^{k*}))^2 integer entries
  STAIR  one form, staircase ((delta-1)t, ..., t, 0), t = floor(D/(2(delta-1))):
         > r^2/2 with r >= (D/(2(delta-1)))^{delta(delta-1)/2}
  TOTAL  all forms on the shapes whose delta-1 adjacent row differences lie in {u, ..., 2u},
         u = floor(D/(4(delta-1))), last row 0 (all in step 2 of Construction 17.13; every Weyl
         factor >= u+1): > (u+1)^{delta^2-1}/2 entries in total
  [STAIR and TOTAL: suggested in an independent review; checked against the paper here.]
Displayed values are rounded DOWN (lower bounds).
"""
import math, sys
import crossover_v2 as kem
import frontier as glob
import mldsa as dsa
from crossover_v2 import is_prime, order_mod_pow2, log2_delta

def log2_theta0(N): return math.log2(17 * N) + 0.5 * math.log2(math.log(2 * N * N))

def log2_D(N, delta):
    tau = delta * delta // 4
    log2_a0 = math.ceil(math.log2(6) + 4 * log2_theta0(N))
    log2_Theta = delta * delta + log2_a0
    return math.log2(16 * tau) + 22 * log2_Theta

def floor_rect(n, ks):
    N, delta = n // 2, 2 * ks
    lD = log2_D(N, delta)
    return 2 * (math.log2(N) + sum(lD - math.log2(j - i) for i in range(1, ks + 1) for j in range(ks + 1, delta + 1)))

def floor_stair(n, ks):
    N, delta = n // 2, 2 * ks
    return 2 * (delta * (delta - 1) // 2) * (log2_D(N, delta) - math.log2(2 * (delta - 1))) - 1

def floor_total(n, ks):
    N, delta = n // 2, 2 * ks
    return (delta * delta - 1) * (log2_D(N, delta) - math.log2(4 * (delta - 1))) - 1

# ------------------------------------------------------------------ baselines in log space
def primal_beta_log(n, d, log2sigma, log2q, nsamples=None):
    """primal uSVP core-SVP block size (ADPS16), d n secret coefficients, up to `nsamples` samples"""
    dim_s = d * n
    ms_max = nsamples if nsamples else dim_s
    def ok(beta):
        ld, lhs = log2_delta(beta), log2sigma + 0.5 * math.log2(beta)
        step = max(1, ms_max // 200)
        # include ms_max itself: for huge q, stopping short of it costs log2(q) * (ms_max - ms) / (4 dn) bits
        for ms in list(range(step, ms_max + 1, step)) + [ms_max]:
            Dm = ms + dim_s + 1
            if beta > Dm: continue
            if lhs <= ld * (2 * beta - Dm - 1) + log2q * ms / Dm: return True
        return False
    lo, hi = 50, dim_s + ms_max + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid): hi = mid
        else: lo = mid + 1
    return lo

def eta_needed_log(n, d, log2q, B0=math.sqrt(3)):
    k = 2 * d
    ln2q = (log2q + 1) * math.log(2)
    for i in range(1, 100001):
        eta = i / 100000
        if 12 * 1.5 ** k * ln2q * math.exp(-eta * n / 5) + math.exp(-eta * eta * k * n / B0 ** 4) < 0.5:
            return eta
    return None

def hardest_qbkz(n, d, log2q):
    """square, equal-width instance at the edge of (Small ratio) for modulus 2^log2q"""
    eta = eta_needed_log(n, d, log2q)
    log2sigma = log2q / 2 - eta - math.log2(1.0001) - 0.5 * math.log2(2 * d * n)
    return 0.265 * primal_beta_log(n, d, log2sigma, log2q), eta

# ------------------------------------------------------------------ families
def kem_rows(d, eta1, a_range):
    for a in a_range:
        n = 2 ** a
        yield a, 0.265 * kem.primal_beta(n, d, eta1, kem.family_q(n)), 0.265 * (2 * d * n + 1)

def square_rows(d, a_range):
    for a in a_range:
        n = 2 ** a
        yield a, glob.frontier_row(n, d)["qbkz"], 0.265 * (2 * d * n + 1)

def dsa_rows(rows, cols, eta, a_range):
    ss, se = dsa.widths(eta)
    for a in a_range:
        n = 2 ** a
        b = dsa.primal_beta_scaled(n, cols, rows, ss, se, dsa.family_q(n))
        yield a, 0.265 * b, 0.265 * ((rows + cols) * n + 1)

def ntru_rows(a_range, q=12289):
    for a in a_range:
        n = 2 ** a
        b = glob.primal_beta_sigma(n, 1, 1.17 * math.sqrt(q / (2 * n)), q)
        yield a, 0.265 * b, 0.265 * (2 * n + 1)

def analyse(ks, rows, show=()):
    model_x = robust_last = None
    lines = []
    for a, qb, ceil in rows:
        n = 2 ** a
        ft = floor_total(n, ks)
        if model_x is None and ft <= qb: model_x = a
        if ft > ceil: robust_last = a
        if a in show:
            lines.append(f"    2^{a:<3} total {math.floor(ft):>12}  stair {math.floor(floor_stair(n, ks)):>12}  "
                         f"model {qb:>12.0f}  ceiling {ceil:>12.0f}")
    return model_x, robust_last, lines

# ------------------------------------------------------------------ (Large modulus), every prime
def large_mod_ok(n, d, q, theta):
    k = 2 * d
    return math.log(theta) + k * math.log(10 * (math.log(n) + 2)) <= (d / 2) * math.log(q)

def every_prime_status(a, d, ratio=13):
    """(Large modulus) for every prime q >= ratio*n (omega = 1, m = d). theta_q = 2^{1/f}, f = order
    of q mod 2n, a power of two. Returns (holds, witness) with an exhaustive check of the classes
    f = 1 and f = 2 below their bounds, and a sufficient check for f >= 4."""
    n = 2 ** a
    k, two_n = 2 * d, 2 * n
    T = k * math.log(10 * (math.log(n) + 2))                        # ln of t0^k
    bound = lambda f: math.exp((T + math.log(2) / f) * 2 / d)       # q below this fails for order f
    lo = ratio * n
    q0 = lo
    while not is_prime(q0): q0 += 1
    if not large_mod_ok(n, d, q0, 1.0):
        return False, f"least prime {q0} fails even with theta_q = 1"
    if lo < bound(4):
        return None, "f >= 4 not settled by the sufficient check"
    roots = {1: [1], 2: [two_n - 1, n - 1, n + 1]}                   # residues of order 1 and 2 mod 2n
    for f, res in roots.items():
        for r in res:
            q = (lo - r + two_n - 1) // two_n * two_n + r
            while q < bound(f):
                if q >= lo and is_prime(q) and order_mod_pow2(q, two_n) == f:
                    return False, f"prime {q} (order {f}) fails"
                q += two_n
    return True, "every prime passes"

def sufficient_onset(d, ratio=13):
    for a in range(8, 40):
        n = 2 ** a
        if large_mod_ok(n, d, ratio * n, 2.0): return a

if __name__ == "__main__":
    print("Deployed sizes (log2 entries, rounded down):")
    for name, n, ks in (("ML-KEM-512", 256, 5), ("ML-KEM-768", 256, 7), ("ML-KEM-1024 / ML-DSA-44", 256, 9),
                        ("ML-DSA-65", 256, 12), ("ML-DSA-87", 256, 16),
                        ("NTRU, Falcon-512", 512, 2), ("NTRU, Falcon-1024", 1024, 2)):
        print(f"  {name:24} log2 D >= {log2_D(n // 2, 2 * ks):9.2f}  rect {math.floor(floor_rect(n, ks)):>11}"
              f"  stair {math.floor(floor_stair(n, ks)):>11}  total {math.floor(floor_total(n, ks)):>11}")

    print("\nML-KEM families: crossover (model beta), floor above beta-ceiling through (TOTAL floor)")
    for nm, (d, eta1) in kem.ML_KEM.items():
        mx, rl, lines = analyse(2 * d + 1, kem_rows(d, eta1, range(8, 25)), show=range(18, 24))
        print(f"  {nm}: crossover 2^{mx}; above ceiling through 2^{rl}")
        print("\n".join(lines))
    print("\nSquare, equal-width instances (least admissible prime, sigma at the (Small ratio) edge):")
    for d in (1, 2, 3, 4):
        mx, rl, lines = analyse(2 * d + 1, square_rows(d, range(8, 25)), show=range(17, 24))
        print(f"  rank {d}: crossover 2^{mx}; above ceiling through 2^{rl}")
        print("\n".join(lines))
    print("\nML-DSA families:")
    for nm, (rows, cols, eta) in dsa.ML_DSA.items():
        mx, rl, _ = analyse(rows + cols + 1, dsa_rows(rows, cols, eta, range(8, 27)))
        print(f"  {nm}: crossover 2^{mx}; above ceiling through 2^{rl}")
    print("\nNTRU, Falcon-shaped (q = 12289):")
    mx, rl, lines = analyse(2, ntru_rows(range(9, 24)), show=(9, 10, 15, 16, 17, 18))
    print(f"  crossover 2^{mx}; above ceiling through 2^{rl}")
    print("\n".join(lines))

    print("\n(Large modulus) for every prime q >= 13n:")
    for d in (2, 3, 4):
        st = {a: every_prime_status(a, d) for a in (27, 28)}
        print(f"  d={d}: 2^27 -> {st[27]};  2^28 -> {st[28]};  sufficient (theta=2, q=13n) onset 2^{sufficient_onset(d)}")
