# Larger runs + reference-sampler variant (Falcon reference: n=512 coefficients are sums of 2 draws
# of the n=1024 discrete Gaussian, sigma_1024 = 1.17 sqrt(q/2048)).
import numpy as np, math, sys
from falcon_sim import Q, dgauss_table, embeddings

def run(n, trials, variant, seed, batch=4000):
    rng = np.random.default_rng(seed)
    if variant == "direct":
        xs, p = dgauss_table(1.17 * math.sqrt(Q / (2 * n))); reps = 1
    else:
        xs, p = dgauss_table(1.17 * math.sqrt(Q / 2048)); reps = 1024 // n
    b2 = 1.17 ** 2 * Q
    gms, drawn = [], 0
    while len(gms) < trials:
        f = sum(rng.choice(xs, size=(batch, n), p=p) for _ in range(reps)).astype(float)
        g = sum(rng.choice(xs, size=(batch, n), p=p) for _ in range(reps)).astype(float)
        a = np.abs(embeddings(f, n)) ** 2 + np.abs(embeddings(g, n)) ** 2
        ok = (a.mean(1) <= b2) & ((Q * Q / a).mean(1) <= b2)
        gms.extend(np.exp(np.log(a[ok]).mean(1)).tolist()); drawn += batch
    r = np.array(gms[:trials]) / Q
    k = int((r < 1).sum())
    p_hat = k / trials
    # Wilson 95% interval
    z = 1.96; den = 1 + z*z/trials
    c = (p_hat + z*z/(2*trials)) / den; h = z*math.sqrt(p_hat*(1-p_hat)/trials + z*z/(4*trials*trials)) / den
    return p_hat, c - h, c + h, np.sqrt(r).mean(), trials / drawn

if __name__ == "__main__":
    T = int(sys.argv[1])
    for n, variant in ((512, "direct"), (512, "reference"), (1024, "direct")):
        p, lo, hi, nd, acc = run(n, T, variant, seed=11 + n)
        print(f"Falcon-{n} [{variant}]: {T} accepted keys; meeting Cor. 13.8: {100*p:.3f}% "
              f"(95% CI {100*lo:.3f}-{100*hi:.3f}%); mean nd(L)/sqrt(q) = {nd:.4f}; acceptance {acc:.3f}")
