"""
ML-DSA key families (Paper 1, Section 12.5; Lean PaperDetails/P01/Families.lean, `dsaKey k l eta`):
  d = l (secret rank), m = k (rows), q prime >= 32736 n, s1, s2 uniform in [-eta, eta],
  samples t1-part: e = s2 + chi(v) with chi = -t_l, |t_l| <= 2^12, second moment of the rounding
  at most 1.005 * M with M = 1023 * sum_{r in (-2^12, 2^12]} r^2 / 8380417 (the standard's).
Theorem C(c) (rounded samples), from PaperDefs/P01/PartTwo.lean:
  (Large modulus) theta_q * (10 (ln n + 2))^K <= (q/omega)^{dm/K},   K = d + m, omega = sigma_e/sigma_s
  (Small ratio)   sigma/q <= q^{-d/K} / (2^eta * gamma0 * sqrt(K n)),  sigma = sigma_s^{d/K} sigma_e^{m/K}
  B0 sigma_s <= sqrt(q/n);  |coeff s| <= B0 sigma_s,  |coeff e| <= B0 sigma_e
  failure  12 (3/2)^K ln(2q) e^{-eta n/5} + 2 exp(-eta^2 K n /(2 B0^4)) + Pr[s = 0]
Galactic query rank K + 1 at ring degree n; lower bound 2 log2 R as in crossover_v2.
Baseline: primal uSVP, core-SVP, with the secret rescaled by nu = sigma_e/sigma_s.
"""
import math, sys
sys.path.insert(0, "/home/claude/crossover")
from crossover_v2 import is_prime, order_mod_pow2, log2_delta, log2_rank_v2

ML_DSA = {"ML-DSA-44": (4, 4, 2), "ML-DSA-65": (6, 5, 4), "ML-DSA-87": (8, 7, 2)}  # (rows k, cols l, eta)
M_STD = 1023 * sum(r * r for r in range(-2 ** 12 + 1, 2 ** 12 + 1)) / 8380417

def widths(eta):
    ss2 = eta * (eta + 1) / 3
    se2 = ss2 + 1.005 * M_STD
    return math.sqrt(ss2), math.sqrt(se2)

def primal_beta_scaled(n, d, m, sig_s, sig_e, q):
    """secret dim d n, up to m n samples; secret rescaled by nu so both parts have width sig_e"""
    lq, dim_s = math.log2(q), d * n
    lnu = math.log2(sig_e / sig_s)
    def ok(beta):
        ld, lhs = log2_delta(beta), math.log2(sig_e) + 0.5 * math.log2(beta)
        step = max(1, (m * n) // 200)
        for ms in range(step, m * n + 1, step):
            D = ms + dim_s + 1
            if beta > D: continue
            if lhs <= ld * (2 * beta - D - 1) + (lq * ms + lnu * dim_s) / D: return True
        return False
    lo, hi = 50, (m + d) * n + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid): hi = mid
        else: lo = mid + 1
    return lo

def family_q(n):
    q = 32736 * n
    while not is_prime(q): q += 1
    return q

def check(n, rows, cols, eta, q):
    d, m = cols, rows
    K = d + m
    ss, se = widths(eta)
    omega = se / ss
    B0 = max(eta / ss, (eta + 2 ** 12) / se)
    sigma = ss ** (d / K) * se ** (m / K)
    t0 = 10 * (math.log(n) + 2)
    f = order_mod_pow2(q, 2 * n)
    large = math.log(2 ** (1 / f)) + K * math.log(t0) <= (d * m / K) * math.log(q / omega)
    coeff_ok = B0 * ss <= math.sqrt(q / n)
    rho = q ** (m / K) / (sigma * math.sqrt(K * n))  # need 2^eta * gamma0 <= rho, gamma0 > 1
    p_s0 = (1 / (2 * eta + 1)) ** (d * n)
    if rho <= 1:
        return large, coeff_ok, rho, float("inf")
    eta_max = min(1.0, math.log2(rho))
    fail = (12 * 1.5 ** K * math.log(2 * q) * math.exp(-eta_max * n / 5)
            + 2 * math.exp(-eta_max ** 2 * K * n / (2 * B0 ** 4)) + p_s0)
    return large, coeff_ok, rho, fail

if __name__ == "__main__":
    print("Validation of the baseline (spec model, error = s2 only; Dilithium core-SVP 123 / 182 / 252):")
    for name, (rows, cols, eta) in ML_DSA.items():
        ss = math.sqrt(eta * (eta + 1) / 3)
        b = primal_beta_scaled(256, cols, rows, ss, ss, 8380417)
        print(f"  {name}: beta = {b}, classical 2^{0.292*b:.0f}")
    print("\nPaper's remark at n = 256, q = 8380417 (failure bound should exceed 1):")
    for name, (rows, cols, eta) in ML_DSA.items():
        large, cok, rho, fail = check(256, rows, cols, eta, 8380417)
        print(f"  {name}: rho = {rho:.3f}, least failure bound = {fail:.3g}, Large modulus {large}")
    print()
    for name, (rows, cols, eta) in ML_DSA.items():
        d, m = cols, rows
        K = d + m
        ss, se = widths(eta)
        print(f"{name}: d = {d}, m = {m}, query rank {K + 1}, sigma_s = {ss:.3f}, sigma_e = {se:.1f}")
        cost_x, app = None, None
        for a in range(8, 33):
            n = 2 ** a
            q = family_q(n)
            large, cok, rho, fail = check(n, rows, cols, eta, q)
            ok_app = large and cok and fail < 0.5
            gal = 2 * log2_rank_v2(n, K + 1)
            b = primal_beta_scaled(n, d, m, ss, se, q)
            qb = 0.265 * b
            if cost_x is None and gal < qb: cost_x = a
            if app is None and ok_app: app = a
            if a in (8, 16, 20, 22, 24, 26, 27, 28, 29, 30) or a == cost_x:
                print(f"  2^{a:<3} qBKZ {qb:>12.0f}  galactic>= {gal:>10.0f}  LargeMod {str(large):5}  fail {fail:.2g}")
        print(f"  cost crossover 2^{cost_x}; Theorem C applies from 2^{app}\n")
