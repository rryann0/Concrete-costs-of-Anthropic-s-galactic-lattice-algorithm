"""
Crossover analysis: Anthropic's quasi-polynomial quantum Module-LWE algorithm
(Paper 1, "Galactic quasi-polynomial quantum algorithms...") vs. lattice reduction.

Galactic side (rigorous LOWER bound on cost, from Remark 23.9 of Paper 1):
  For module rank k (= k* of Table 2; for Theorem C, k* = d+m+1 when J is small),
  ring degree n = 2N, the sampling oracle is called on instances of rank over Z
      R > (D/(2k))^(k^2),   with  D >= 2^(88 k^2) * (17 N)^88.
  Writing one such instance takes at least R steps, so log2(steps) >= log2(R).
  The paper's weaker simplification is R >= n^(52 k^2).

Baseline side: primal uSVP attack, core-SVP methodology (ADPS16, as in the
Kyber/ML-KEM specification): smallest BKZ block size beta that succeeds,
cost 2^(0.292 beta) classical, 2^(0.265 beta) quantum (sieving exponents).

Parameter families follow Section 12.5 of Paper 1: n a power of two >= 256,
ranks and eta of the ML-KEM parameter set, q the smallest prime >= 13 n
(but at least 3329, so n = 256 reproduces the standard).
"""
import math

ML_KEM = {  # name: (rank d, eta1)
    "ML-KEM-512": (2, 3),
    "ML-KEM-768": (3, 2),
    "ML-KEM-1024": (4, 2),
}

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
    q = max(13 * n, 3329)
    while not is_prime(q): q += 1
    return q

def log2_delta(beta):
    # root-Hermite factor of BKZ-beta (Chen's formula), base-2 log
    return math.log2(((math.pi * beta) ** (1 / beta)) * beta / (2 * math.pi * math.e)) / (2 * (beta - 1))

def primal_beta(n, d, eta, q):
    """Smallest beta for the primal uSVP attack (ADPS16 / 2016 estimate).
    Secret dimension dn, up to dn LWE samples, secret and error ~ CBD(eta)."""
    sigma = math.sqrt(eta / 2)
    lq = math.log2(q)
    dim_s = d * n
    best = None
    # scan beta upward; for each beta, check whether some sample count m works
    lo, hi = 50, 2 * dim_s + 1  # beta can never exceed the lattice dimension
    def ok(beta):
        ld = log2_delta(beta)
        lhs = math.log2(sigma) + 0.5 * math.log2(beta)
        # try m on a coarse grid then refine (condition is unimodal-ish in m)
        step = max(1, dim_s // 200)
        for m in range(step, dim_s + 1, step):
            D = m + dim_s + 1
            if beta > D: continue  # block larger than lattice: try more samples
            rhs = ld * (2 * beta - D - 1) + lq * m / D
            if lhs <= rhs: return True
        return False
    while lo < hi:  # binary search: ok() is monotone in beta
        mid = (lo + hi) // 2
        if ok(mid): hi = mid
        else: lo = mid + 1
    return lo

def galactic_log2_steps(n, k):
    """log2 of the Remark 23.9 lower bound on sampler-instance rank."""
    N = n // 2
    log2_D = 88 * k * k + 88 * math.log2(17 * N)
    return k * k * (log2_D - math.log2(2 * k))

def galactic_log2_simple(n, k):
    return 52 * k * k * math.log2(n)

if __name__ == "__main__":
    # validation against the ML-KEM spec (core-SVP: ~118 / ~182 / ~256 classical bits)
    print("Validation at n = 256 (expect core-SVP ~118 / ~182 / ~256 for 512/768/1024):")
    for name, (d, eta) in ML_KEM.items():
        b = primal_beta(256, d, eta, 3329)
        print(f"  {name}: beta = {b}, classical 2^{0.292*b:.0f}, quantum 2^{0.265*b:.0f}")
    print()
    for name, (d, eta) in ML_KEM.items():
        k = d + d + 1  # k* = d + m + 1 with m = d samples (rank-d square system)
        print(f"{name}  (module rank d={d}, k* = {k})")
        print(f"  {'n':>9} {'q':>10} {'beta':>8} {'classical':>11} {'quantum':>9}"
              f" {'galactic>=':>11} {'(n^52k^2)':>10}")
        cross = None
        for e in range(8, 25):
            n = 2 ** e
            q = family_q(n)
            b = primal_beta(n, d, eta, q)
            c, qu = 0.292 * b, 0.265 * b
            g, gs = galactic_log2_steps(n, k), galactic_log2_simple(n, k)
            mark = ""
            if cross is None and g < qu:
                cross = n; mark = "  <-- galactic lower bound first below quantum BKZ"
            print(f"  2^{e:<7} {q:>10} {b:>8} {c:>11.0f} {qu:>9.0f} {g:>11.0f} {gs:>10.0f}{mark}")
        print()
