"""
Do genuine Falcon keys satisfy the hypothesis of Paper 1, Corollary 13.8?

Corollary 13.8: if Nm(f f* + g g*)^{1/n} < q (geometric mean over the n complex embeddings),
then the canonical filtration of the NTRU lattice M_h is 0 < L < M_h, with L the saturated
rank-one submodule containing (f, g); Theorem D(b) then computes L (any power-of-two n,
no modulus condition), at galactic cost. The paper says "The keys of Falcon are not treated."

Falcon key generation (spec v1.2, Alg. 5): f, g ~ D_{Z^n, sigma_fg}, sigma_fg = 1.17 sqrt(q/(2n)),
q = 12289; restart unless gamma = max(||(g, -f)||, ||(q f*/(f f* + g g*), q g*/(f f* + g g*))||)
<= 1.17 sqrt(q). (f must also be invertible mod q and NTRUSolve must succeed; these depend on
arithmetic, not on the embedding magnitudes, and are not simulated.)

With a_j = |f(z_j)|^2 + |g(z_j)|^2 at the roots z_j of x^n + 1:
  ||(f, g)||^2 = mean_j a_j,   ||(q f*/., q g*/.)||^2 = mean_j q^2 / a_j,   GM = exp(mean_j ln a_j).
"""
import numpy as np, math, sys

Q = 12289

def dgauss_table(sigma):
    K = int(math.ceil(12 * sigma))
    xs = np.arange(-K, K + 1)
    p = np.exp(-xs.astype(float) ** 2 / (2 * sigma * sigma))
    return xs, p / p.sum()

def embeddings(coeffs, n):
    # values at zeta^(2j+1), zeta = exp(i pi / n): twist then FFT
    twist = np.exp(1j * np.pi * np.arange(n) / n)
    return np.fft.fft(coeffs * twist, axis=-1)

def simulate(n, trials, batch=4000, seed=1):
    rng = np.random.default_rng(seed)
    sigma = 1.17 * math.sqrt(Q / (2 * n))
    xs, p = dgauss_table(sigma)
    bound2 = 1.17 ** 2 * Q
    gm_acc, am_acc, gm_all = [], [], []
    drawn = 0
    while len(gm_acc) < trials:
        f = rng.choice(xs, size=(batch, n), p=p).astype(float)
        g = rng.choice(xs, size=(batch, n), p=p).astype(float)
        a = np.abs(embeddings(f, n)) ** 2 + np.abs(embeddings(g, n)) ** 2
        am = a.mean(axis=1)
        dual = (Q * Q / a).mean(axis=1)
        gm = np.exp(np.log(a).mean(axis=1))
        ok = (am <= bound2) & (dual <= bound2)
        drawn += batch
        gm_all.append(gm)
        gm_acc.extend(gm[ok].tolist()); am_acc.extend(am[ok].tolist())
    gm_acc = np.array(gm_acc[:trials]); am_acc = np.array(am_acc[:trials])
    gm_all = np.concatenate(gm_all)
    return dict(sigma=sigma, accept_rate=trials / drawn if drawn else 0,
                frac_acc=(gm_acc < Q).mean(), frac_all=(gm_all < Q).mean(),
                gm_mean=(gm_acc / Q).mean(), gm_sd=(gm_acc / Q).std(),
                gm_q=np.quantile(gm_acc / Q, [0.01, 0.5, 0.99]),
                am_mean=(am_acc / Q).mean(), n_acc=len(gm_acc))

if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    for n in (512, 1024):
        r = simulate(n, trials)
        se = math.sqrt(r["frac_acc"] * (1 - r["frac_acc"]) / r["n_acc"])
        print(f"Falcon-{n}: sigma_fg = {r['sigma']:.3f}, keygen acceptance ~ {r['accept_rate']:.3f}")
        print(f"  accepted keys: mean ||(f,g)||^2/q = {r['am_mean']:.4f}")
        print(f"  Nm(ff*+gg*)^(1/n) / q: mean {r['gm_mean']:.4f}, sd {r['gm_sd']:.4f}, "
              f"1%/50%/99% = {r['gm_q'][0]:.4f} / {r['gm_q'][1]:.4f} / {r['gm_q'][2]:.4f}")
        print(f"  fraction meeting Corollary 13.8 (GM < q): accepted keys {r['frac_acc']:.4f} "
              f"(+/- {1.96*se:.4f}), all drawn (f,g) {r['frac_all']:.4f}")
