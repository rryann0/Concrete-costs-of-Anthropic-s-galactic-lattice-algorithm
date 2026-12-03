"""
Explicit genuine Falcon keys that meet the hypothesis of Corollary 13.8, at both standard degrees.
Key i of a run is the i-th output of keygen_dump.c (seeded by SHAKE256("falcon-cor13.8" || logn || i)),
so anyone can regenerate it with `./keygen_9 1 i` or `./keygen_10 1 i`. Each listed key is checked with
exact integer arithmetic: Nm(f f* + g g*) < q^n. The SHA-256 of the bytes f || g identifies the key.
"""
import hashlib, math, sys
import numpy as np
from falcon_sim import Q, embeddings
from falcon_realkeys import load, exact_norm

def witnesses(path, n, first=3):
    f, g = load(path, n)
    a = np.abs(embeddings(f.astype(float), n)) ** 2 + np.abs(embeddings(g.astype(float), n)) ** 2
    ratio = np.exp(np.log(a).mean(1)) / Q
    hits = np.nonzero(ratio < 1)[0]
    pick = list(hits[:first]) + [int(np.argmin(ratio))]
    print(f"Falcon-{n}: {len(hits)} qualifying keys among {len(f)}; first at index {hits[0]}")
    for i in pick:
        Nm = exact_norm(f[i], g[i])
        ok = Nm < Q ** n
        nd = 2 ** ((math.log2(Nm) / n - math.log2(Q)) / 2)      # nd(R(f,g)) / sqrt(q), from the exact norm
        digest = hashlib.sha256(f[i].astype(np.int8).tobytes() + g[i].astype(np.int8).tobytes()).hexdigest()
        tag = " (smallest ratio)" if i == pick[-1] else ""
        print(f"  key {i}{tag}: exact Nm < q^n: {ok}; nd(R(f,g))/sqrt(q) = {nd:.6f}; sha256(f||g) = {digest[:16]}...")

if __name__ == "__main__":
    witnesses(sys.argv[1] if len(sys.argv) > 1 else "keys9.bin", 512)
    witnesses(sys.argv[2] if len(sys.argv) > 2 else "keys10.bin", 1024)
