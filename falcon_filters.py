"""
Which of Falcon's two norm checks removes the pairs that meet Corollary 13.8?
With a_j = |f(z_j)|^2 + |g(z_j)|^2 over the roots z_j of x^n + 1:
  A1 (norm check):          mean_j a_j          <= 1.17^2 q    (an upper bound on the arithmetic mean)
  A2 (Gram-Schmidt check):  mean_j q^2 / a_j    <= 1.17^2 q    (a lower bound on the harmonic mean)
  C  (Corollary 13.8):      exp(mean_j ln a_j)  <  q            (geometric mean)
Since HM <= GM <= AM, A1 can only help C and A2 can only hurt it; this measures by how much.
Sampler: f, g ~ D_{Z, 1.17 sqrt(q/2n)} (as falcon_sim.py), with the reference code's parity rule
(f(1) and g(1) odd) applied by rejection.
"""
import numpy as np, math, sys
from falcon_sim import Q, dgauss_table, embeddings

def run(n, draws, seed, batch=4000):
    rng = np.random.default_rng(seed)
    xs, p = dgauss_table(1.17 * math.sqrt(Q / (2 * n)))
    b2 = 1.17 ** 2 * Q
    counts = {k: [0, 0] for k in ("all", "A1", "A2", "A1&A2")}   # [pairs, of which C]
    done = 0
    while done < draws:
        f = rng.choice(xs, size=(batch, n), p=p)
        g = rng.choice(xs, size=(batch, n), p=p)
        odd = (f.sum(1) % 2 == 1) & (g.sum(1) % 2 == 1)
        f, g = f[odd].astype(float), g[odd].astype(float)
        a = np.abs(embeddings(f, n)) ** 2 + np.abs(embeddings(g, n)) ** 2
        A1 = a.mean(1) <= b2
        A2 = (Q * Q / a).mean(1) <= b2
        C = np.exp(np.log(a).mean(1)) < Q
        for key, m in (("all", np.ones_like(A1)), ("A1", A1), ("A2", A2), ("A1&A2", A1 & A2)):
            counts[key][0] += int(m.sum()); counts[key][1] += int((m & C).sum())
        done += len(f)
    return counts

if __name__ == "__main__":
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    for n in (512, 1024):
        c = run(n, draws, seed=99 + n)
        tot = c["all"][0]
        print(f"Falcon-{n}: {tot} candidate pairs (parity applied)")
        for key in ("all", "A1", "A2", "A1&A2"):
            k, kc = c[key]
            print(f"  {key:6}: pass rate {k / tot:7.4f}   meeting C among them {100 * kc / k:6.2f}%   ({kc} of {k})")
