"""
v5: bounds_v4 plus a lower bound on the absolute constant C_M (suggested in an independent review).

Section 16.2: M is a power of two in [x, 4x], x = exp(C_M L), L = ln(2N) + delta^2 + ln(1/eta), with
C_M absolute (Section 16.2; Remark 23.7 chooses it before N, delta, eta). Lemma 16.4 / Remark 23.9 give
M >= e^{c_Q} = Theta^22 and Definition 22.2 gives Theta >= 2^{delta^2} a0, for every input of
Theorem 14.1 (N a power of two, delta >= 2, 0 < eta <= 1). So at any one input
    4 e^{C_M L} >= M >= Theta^22   =>   C_M >= (22 log2 Theta - 2) ln 2 / L,
and the best choice (delta = 2, eta = 1, scanned over N) gives C_M >= 93.698... at N = 256.
At the top-level query Approx runs with eta = 1/N (Section 24), so L = ln(2N^2) + delta^2 and
    log2 D >= log2(16 tau) + ceil(C_M L / ln 2).
Every floor below uses the larger of this and the bounds_v4 value. Displayed values are rounded down.
'First degree not excluded' is the least ring degree at which the floor no longer exceeds the modeled
lattice-reduction cost; it bounds where a crossover could occur from below and says nothing about the
algorithm's actual work there.
"""
import math, sys
import crossover_v2 as kem
import frontier as glob
import mldsa as dsa
import bounds_v4 as v4

def log2_theta0(N): return math.log2(17 * N) + 0.5 * math.log2(math.log(2 * N * N))

def cm_lower_bound():
    best = 0.0
    for e in range(0, 61):
        N = 2 ** e
        log2_Theta = 4 + math.ceil(math.log2(6) + 4 * log2_theta0(N))
        best = max(best, (22 * log2_Theta - 2) * math.log(2) / (math.log(2 * N) + 4))
    return best * (1 - 1e-12)   # keep it a strict lower bound under rounding

CM = cm_lower_bound()

def log2_D(N, delta):
    tau = delta * delta // 4
    L = math.log(2 * N * N) + delta * delta            # eta = 1/N
    via_cm = math.log2(16 * tau) + math.ceil(CM * L / math.log(2))
    return max(via_cm, v4.log2_D(N, delta))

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

def analyse(ks, rows, show=()):
    first_open = excluded_all_beta = None
    lines = []
    for a, qb, ceil in rows:
        ft = floor_total(2 ** a, ks)
        if first_open is None and ft <= qb: first_open = a
        if ft > ceil: excluded_all_beta = a
        if a in show:
            lines.append(f"    2^{a:<3} floor {math.floor(ft):>12}  model {qb:>12.0f}  ceiling {ceil:>12.0f}")
    return first_open, excluded_all_beta, lines

if __name__ == "__main__":
    print(f"C_M >= {CM:.6f}\n")
    print("Deployed sizes (log2 entries, rounded down):")
    for name, n, ks in (("ML-KEM-512", 256, 5), ("ML-KEM-768", 256, 7), ("ML-KEM-1024 / ML-DSA-44", 256, 9),
                        ("ML-DSA-65", 256, 12), ("ML-DSA-87", 256, 16),
                        ("NTRU, Falcon-512", 512, 2), ("NTRU, Falcon-1024", 1024, 2)):
        print(f"  {name:24} log2 D >= {log2_D(n // 2, 2 * ks):10.2f}  rect {math.floor(floor_rect(n, ks)):>11}"
              f"  stair {math.floor(floor_stair(n, ks)):>11}  total {math.floor(floor_total(n, ks)):>11}")
    print("\nML-KEM families: first degree not excluded (model beta); excluded for every beta through")
    for nm, (d, eta1) in kem.ML_KEM.items():
        fo, ex, lines = analyse(2 * d + 1, v4.kem_rows(d, eta1, range(8, 28)), show=range(19, 26))
        print(f"  {nm}: first not excluded 2^{fo}; excluded for every beta through 2^{ex}")
        print("\n".join(lines))
    print("\nSquare, equal-width instances:")
    for d in (1, 2, 3, 4):
        fo, ex, lines = analyse(2 * d + 1, v4.square_rows(d, range(8, 28)), show=range(18, 26))
        print(f"  rank {d}: first not excluded 2^{fo}; excluded for every beta through 2^{ex}")
        print("\n".join(lines))
    print("\nML-DSA families:")
    for nm, (rows, cols, eta) in dsa.ML_DSA.items():
        fo, ex, _ = analyse(rows + cols + 1, v4.dsa_rows(rows, cols, eta, range(8, 31)))
        print(f"  {nm}: first not excluded 2^{fo}; excluded for every beta through 2^{ex}")
    print("\nNTRU, Falcon-shaped (q = 12289):")
    fo, ex, lines = analyse(2, v4.ntru_rows(range(9, 26)), show=range(16, 22))
    print(f"  first not excluded 2^{fo}; excluded for every beta through 2^{ex}")
    print("\n".join(lines))
