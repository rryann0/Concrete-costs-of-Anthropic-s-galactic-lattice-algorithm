# Independent checks of falcon_sim.py's formulas on small random examples, with exact polynomial arithmetic.
import numpy as np, math
from fractions import Fraction
from falcon_sim import embeddings
rng = np.random.default_rng(7)
n, q = 16, 12289
def polymul(a, b, n):  # mod x^n + 1
    r = [0] * n
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            k = i + j
            if k < n: r[k] += x * y
            else: r[k - n] -= x * y
    return r
def adj(a, n):  # a(x^{-1}) mod x^n+1
    return [a[0]] + [-a[n - i] for i in range(1, n)]
for t in range(3):
    f = rng.integers(-5, 6, n).tolist(); g = rng.integers(-5, 6, n).tolist()
    # 1) ||(f,g)||^2 from coefficients vs mean of a_j
    a = np.abs(embeddings(np.array(f, float), n))**2 + np.abs(embeddings(np.array(g, float), n))**2
    print("norm2 coeff", sum(x*x for x in f+g), " fft", round(a.mean(), 6))
    # 2) Nm(ff*+gg*) exactly via resultant-free route: product of embeddings vs numpy determinant of mult. matrix
    u = [x + y for x, y in zip(polymul(f, adj(f, n), n), polymul(g, adj(g, n), n))]
    M = np.array([[0]*n for _ in range(n)], float)
    for i in range(n):
        e = [0]*n; e[i] = 1
        col = polymul(u, e, n)
        M[:, i] = col
    sign, logdet = np.linalg.slogdet(M)
    print("  log Nm: det of mult matrix", round(logdet, 6), " sum log a_j", round(np.log(a).sum(), 6))
