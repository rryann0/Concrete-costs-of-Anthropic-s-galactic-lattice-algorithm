"""
v3: one consistent set of lower bounds for Paper 1's method, with every constant taken from the
paper as written (anthropics/formal-math, lattices/, commit 6bb031d).

Top-level filtration query of rank k* over R = Z[x]/(x^n+1)  ->  lattice U of rank delta = 2 k*
over O_N, N = n/2 (Definition 15.6). Approx on U (Construction 17.15) always runs at least one
outer iteration (A0 >= 1 > A*, proof of Theorem 17.16), and every outer iteration ends with the
second stage (Construction 17.13).

Constants (all lower bounds, as printed):
  Theta0(N) = 17 N ln^{1/2}(2 N^2)                       Theorem 14.1(c)
  a0 >= 6 Theta0(N)^4                                     Definition 17.7 (C_a >= 6, Prop. 23.5)
  Theta >= 2^{delta^2} a0                                 Definition 22.2
  M >= e^{c_Q} = Theta^22,  D = 16 tau M,  tau = floor(delta^2/4)    Lemma 16.4, Section 16.2

Two floors on the work of one execution (each object must be written, at least one step per entry):
  RECT  the sampling instance of Remark 23.9: Gram matrix over Z of L_{D,k*}, rank
        R = N dim V_(D^{k*})(GL_delta)  ->  R^2 entries                     (Definition 9.5)
  STAIR the form that the second stage computes on L_nu for the staircase
        nu = ((delta-1)t, ..., t, 0), t = floor(D / (2(delta-1)))  (at most D/2 columns, a_delta = 0,
        so it is in the loop of Construction 17.13 step 2); by Weyl's formula
        r = dim V_nu = (1+t)^{delta(delta-1)/2}  ->  r(r+1)/2 entries over E (Definition C.2)
        [staircase idea: suggested in an independent review]

Lattice reduction: primal core-SVP 0.265*beta (model beta from the earlier scripts) and the
model-free ceiling 0.265 * (full embedding dimension), since beta never exceeds it.
"""
import math, sys
sys.path.insert(0, "/home/claude/crossover")
import crossover_v2 as kem
import frontier as glob
import mldsa as dsa

LOG2E = math.log2(math.e)

def log2_theta0(N): return math.log2(17 * N) + 0.5 * math.log2(math.log(2 * N * N))

def log2_D(N, delta):
    tau = delta * delta // 4
    log2_a0 = math.log2(6) + 4 * log2_theta0(N)
    log2_Theta = delta * delta + log2_a0
    return math.log2(16 * tau) + 22 * log2_Theta

def floor_rect(n, kstar):
    N, delta = n // 2, 2 * kstar
    lD = log2_D(N, delta)
    s = sum(lD - math.log2(j - i) for i in range(1, kstar + 1) for j in range(kstar + 1, delta + 1))
    return 2 * (math.log2(N) + s)

def floor_stair(n, kstar):
    N, delta = n // 2, 2 * kstar
    lt = log2_D(N, delta) - math.log2(2 * (delta - 1))   # t ~ D / (2(delta-1)); D is astronomically large
    log2_r = (delta * (delta - 1) // 2) * lt
    return 2 * log2_r - 1

# ------------------------------------------------------------------ certificate sizes
def log2_rect_dim(m, g, delta):
    return sum(math.log2(m + j - i) - math.log2(j - i) for i in range(1, g + 1) for j in range(g + 1, delta + 1))

def gauss_binom(a, b):
    num = den = 1
    for i in range(b):
        num *= 2 ** (a - i) - 1
        den *= 2 ** (i + 1) - 1
    return num // den

def cert_sizes(n, kstar):
    """log2 of rational coordinates: one middle form (N r^2), and the whole Theorem A string
    (all subspaces S of U/pU = F_2^delta, all 0 < g < delta), for m = delta^2 and m = m_cert."""
    N, delta = n // 2, 2 * kstar
    nS = sum(gauss_binom(delta, j) for j in range(1, delta))
    out = {}
    for label, m in (("floor", delta * delta),
                     ("explicit", math.ceil(12 * delta * delta * N * math.log(8 * delta * N * N)))):
        one = math.log2(N) + 2 * log2_rect_dim(m, kstar, delta)
        xs = [math.log2(N) + 2 * log2_rect_dim(m, g, delta) for g in range(1, delta)]
        top = max(xs)
        per_S = top + math.log2(sum(2 ** (x - top) for x in xs))  # log2 of the sum, in log space
        out[label] = (m, one, math.log2(nS) + per_S)
    return out, nS

# ------------------------------------------------------------------ families
def kem_rows(d, eta1, a_range):
    for a in a_range:
        n = 2 ** a
        q = kem.family_q(n)
        b = kem.primal_beta(n, d, eta1, q)
        yield a, 0.265 * b, 0.265 * (2 * d * n + 1)

def glob_rows(d, a_range):
    for a in a_range:
        n = 2 ** a
        r = glob.frontier_row(n, d)
        yield a, r["qbkz"], 0.265 * (2 * d * n + 1)

def dsa_rows(rows, cols, eta, a_range):
    ss, se = dsa.widths(eta)
    for a in a_range:
        n = 2 ** a
        q = dsa.family_q(n)
        b = dsa.primal_beta_scaled(n, cols, rows, ss, se, q)
        yield a, 0.265 * b, 0.265 * ((rows + cols) * n + 1)

def ntru_rows(a_range, q=12289):
    for a in a_range:
        n = 2 ** a
        s = 1.17 * math.sqrt(q / (2 * n))
        b = glob.primal_beta_sigma(n, 1, s, q)
        yield a, 0.265 * b, 0.265 * (2 * n + 1)

def analyse(name, kstar, rows, show=()):
    model_x = robust_last = None
    lines = []
    for a, qb, ceil in rows:
        n = 2 ** a
        fs, fr = floor_stair(n, kstar), floor_rect(n, kstar)
        if model_x is None and fs <= qb: model_x = a
        if fs > ceil: robust_last = a
        if a in show: lines.append(f"    2^{a:<3} stair {fs:>12.0f}  rect {fr:>12.0f}  model {qb:>12.0f}  ceiling {ceil:>12.0f}")
    return model_x, robust_last, lines

def large_modulus_lean_threshold(d, ratio=13):
    """least a with 2 (10 (ln n + 2))^k <= (ratio n)^{d/2}: (Large modulus) for EVERY prime q >= ratio*n
    (theta_q <= 2 for primes; the right side grows with q), as in Lean's Cases.lean."""
    k = 2 * d
    for a in range(8, 40):
        n = 2 ** a
        if math.log(2) + k * math.log(10 * (math.log(n) + 2)) <= (d / 2) * math.log(ratio * n):
            return a

if __name__ == "__main__":
    print("Consistency check (same k* = 9 at n = 256): ML-KEM-1024 vs ML-DSA-44")
    print(f"  rect {floor_rect(256, 9):.1f} / {floor_rect(256, 9):.1f};  stair {floor_stair(256, 9):.1f}")
    print("\nDeployed sizes, floors in log2 entries:")
    for name, n, ks in (("ML-KEM-512", 256, 5), ("ML-KEM-768", 256, 7), ("ML-KEM-1024 / ML-DSA-44", 256, 9),
                        ("ML-DSA-65", 256, 12), ("ML-DSA-87", 256, 16),
                        ("NTRU, Falcon-512", 512, 2), ("NTRU, Falcon-1024", 1024, 2)):
        print(f"  {name:24} log2 D = {log2_D(n // 2, 2 * ks):9.1f}   rect {floor_rect(n, ks):>12.0f}   stair {floor_stair(n, ks):>12.0f}")

    print("\nML-KEM families (q = least prime >= 13n): model crossover / robust exclusion (stair floor)")
    for nm, (d, eta1) in kem.ML_KEM.items():
        mx, rl, lines = analyse(nm, 2 * d + 1, kem_rows(d, eta1, range(8, 25)), show=(18, 19, 20, 21, 22, 23))
        print(f"  {nm}: model crossover 2^{mx}; above the beta-ceiling through 2^{rl}")
        print("\n".join(lines))
    print("\nGlobal frontier (every modulus and noise Theorem C admits):")
    for d in (1, 2, 3, 4):
        mx, rl, lines = analyse(f"d={d}", 2 * d + 1, glob_rows(d, range(8, 25)), show=(17, 18, 19, 20, 21, 22, 23))
        print(f"  rank {d}: model crossover 2^{mx}; above the beta-ceiling through 2^{rl}")
        print("\n".join(lines))
    print("\nML-DSA families (q = least prime >= 32736n):")
    for nm, (rows, cols, eta) in dsa.ML_DSA.items():
        mx, rl, _ = analyse(nm, rows + cols + 1, dsa_rows(rows, cols, eta, range(8, 27)))
        print(f"  {nm}: model crossover 2^{mx}; above the beta-ceiling through 2^{rl}")
    print("\nNTRU, Falcon-shaped (q = 12289):")
    mx, rl, lines = analyse("ntru", 2, ntru_rows(range(9, 24)), show=(9, 10, 16, 17, 18, 19, 20))
    print(f"  model crossover 2^{mx}; above the beta-ceiling through 2^{rl}")
    print("\n".join(lines))

    print("\nApplicability, (Large modulus) for every prime q >= 13n (theta_q <= 2, Lean Cases.lean):")
    print("  " + ", ".join(f"d={d}: 2^{large_modulus_lean_threshold(d)}" for d in (2, 3, 4)))

    print("\nCertificate sizes (log2 rational coordinates):")
    for name, n, ks, lr in (("ML-KEM-512", 256, 5, 108), ("ML-KEM-768", 256, 7, 165), ("ML-KEM-1024", 256, 9, 232),
                            ("NTRU, Falcon-512", 512, 2, 128), ("NTRU, Falcon-1024", 1024, 2, 258)):
        cs, nS = cert_sizes(n, ks)
        print(f"  {name:18} subspaces {nS:>12}  "
              + "  ".join(f"{lab}: m={m}, one form {one:.1f}, whole certificate {tot:.1f}" for lab, (m, one, tot) in cs.items())
              + f"  | lattice reduction 2^{lr}")
