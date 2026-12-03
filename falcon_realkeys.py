"""
Corollary 13.8 on genuine Falcon keys, made by PQClean's reference key generation (all checks: parity,
norm, Gram-Schmidt norm, invertibility mod q, NTRUSolve), seeded deterministically by
SHAKE256("falcon-cor13.8" || logn || index) (keygen_dump.c).

For each key: a_j = |f(z_j)|^2 + |g(z_j)|^2, C: Nm(f f* + g g*)^{1/n} = exp(mean ln a_j) < q,
nd(R(f, g)) / sqrt(q) = (GM / q)^{1/2}. Floating-point classification is confirmed with exact integer
field norms (tower of norms down Z[x]/(x^n+1) -> Z) for the first keys and for every key within 0.2%
of the threshold.
"""
import numpy as np, math, sys
from falcon_sim import Q, embeddings

def load(path, n):
    raw = np.fromfile(path, dtype=np.int8)
    k = len(raw) // (2 * n)
    raw = raw[: k * 2 * n].reshape(k, 2, n)
    return raw[:, 0, :].astype(np.int64), raw[:, 1, :].astype(np.int64)

def negacyclic(p, q, n):
    c = np.convolve(p, q)
    out = c[:n].copy()
    out[: len(c) - n] -= c[n:]
    return out

def adj(f):
    return np.concatenate(([f[0]], -f[:0:-1]))

def exact_norm(f, g):
    """Nm_{K/Q}(f f* + g g*) as a Python integer, by halving the degree: N(u0(x^2) + x u1(x^2)) = u0^2 - x u1^2"""
    n = len(f)
    u = negacyclic(f, adj(f), n) + negacyclic(g, adj(g), n)
    u = np.array([int(x) for x in u], dtype=object)
    while len(u) > 1:
        u0, u1 = u[0::2], u[1::2]
        h = len(u0)
        a, b = negacyclic(u0, u0, h), negacyclic(u1, u1, h)
        xb = np.concatenate(([-b[h - 1]], b[: h - 1]))
        u = a - xb
    return int(u[0])

def wilson(k, t, z=1.96):
    p = k / t
    den = 1 + z * z / t
    c = (p + z * z / (2 * t)) / den
    h = z * math.sqrt(p * (1 - p) / t + z * z / (4 * t * t)) / den
    return c - h, c + h

def analyse(path, n, exact_first=20, window=2e-3):
    f, g = load(path, n)
    K = len(f)
    b2 = 1.17 ** 2 * Q
    a = np.abs(embeddings(f.astype(float), n)) ** 2 + np.abs(embeddings(g.astype(float), n)) ** 2
    log_gm = np.log(a).mean(1)
    ratio = np.exp(log_gm) / Q
    C = ratio < 1
    # sanity: these must hold for every genuine key
    parity = bool(((f.sum(1) % 2 == 1) & (g.sum(1) % 2 == 1)).all())
    norms = bool(((a.mean(1) < b2) & ((Q * Q / a).mean(1) < b2)).all())
    # exact confirmation
    idx = sorted(set(range(min(exact_first, K))) | set(np.nonzero(np.abs(ratio - 1) < window)[0].tolist()))
    max_err, flips = 0.0, 0
    for i in idx:
        Nm = exact_norm(f[i], g[i])
        max_err = max(max_err, abs(math.log2(Nm) - log_gm[i] * n / math.log(2)))
        if (Nm < Q ** n) != bool(C[i]): flips += 1
    k = int(C.sum())
    lo, hi = wilson(k, K)
    print(f"Falcon-{n}: {K} genuine keys; parity rule holds: {parity}; both norm checks hold: {norms}")
    print(f"  meeting Corollary 13.8: {k} ({100 * k / K:.3f}%, 95% CI {100 * lo:.3f}-{100 * hi:.3f}%)")
    print(f"  nd(R(f,g))/sqrt(q): mean {np.sqrt(ratio).mean():.4f}, min {np.sqrt(ratio).min():.4f}, "
          f"1%/50%/99% {np.quantile(np.sqrt(ratio), 0.01):.4f} / {np.quantile(np.sqrt(ratio), 0.5):.4f} / "
          f"{np.quantile(np.sqrt(ratio), 0.99):.4f}")
    print(f"  exact integer field norms for {len(idx)} keys (first {min(exact_first, K)} + all within "
          f"{100 * window:.1f}% of the threshold): max |log2 difference| {max_err:.2e} bits, "
          f"classification changes: {flips}")
    return k, K

if __name__ == "__main__":
    analyse(sys.argv[1] if len(sys.argv) > 1 else "keys9.bin", 512)
    analyse(sys.argv[2] if len(sys.argv) > 2 else "keys10.bin", 1024)
