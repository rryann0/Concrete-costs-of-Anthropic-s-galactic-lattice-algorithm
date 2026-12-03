# Concrete costs of Anthropic's galactic lattice algorithm

Scripts behind the technical note of the same name. They analyse Paper 1 of
[anthropics/formal-math, `lattices/`](https://github.com/anthropics/formal-math/tree/main/lattices)
(commit `6bb031d`): lower bounds on the work of its quasi-polynomial quantum algorithm, crossovers
against lattice reduction, and Corollary 13.8 on genuine Falcon keys.

Requires Python 3 with numpy; the Falcon key generator needs gcc and a checkout of
[PQClean](https://github.com/PQClean/PQClean).

| Script | Produces |
| --- | --- |
| `bounds_v4.py` | Galactic floors (sampling instance, largest form, all forms), crossovers against the primal core-SVP model and the β-ceiling, (Large modulus) onsets with their case check |
| `bounds_v3.py` | Certificate sizes |
| `modulus_check.py` | Cost at five moduli up to 2^n for square, equal-width instances |
| `crossover_v2.py`, `frontier.py`, `mldsa.py` | Lattice-reduction baselines and their validation (imported by the above) |
| `keygen_dump.c` | Genuine Falcon keys from PQClean's reference key generation, seeded deterministically |
| `falcon_realkeys.py` | Share of genuine keys meeting Corollary 13.8; exact integer field norms near the threshold |
| `falcon_filters.py` | Separate effect of Falcon's two norm checks |
| `falcon_sim.py`, `falcon_sim2.py`, `falcon_check.py` | First-draft simulation of norm-accepted pairs |

`crossover.py`, `layers.py`, `ntru_layers.py` and `bigq_check.py` belong to earlier drafts and are superseded.

## Rerunning

```sh
python3 bounds_v4.py
python3 bounds_v3.py          # certificate sizes at the end of its output
python3 modulus_check.py
python3 falcon_filters.py 200000
```

Genuine Falcon keys (key `i` is seeded by SHAKE256("falcon-cor13.8" || logn || i), so reruns are identical):

```sh
P=/path/to/PQClean
for L in 9 10; do
  D=$P/crypto_sign/falcon-$((L == 9 ? 512 : 1024))/clean
  gcc -O3 -DLOGN=$L -I$D -I$P/common keygen_dump.c $D/keygen.c $D/fft.c $D/fpr.c $D/codec.c \
      $D/common.c $D/rng.c $D/sign.c $D/vrfy.c $P/common/fips202.c $P/common/randombytes.c -o keygen_$L -lm
done
./keygen_9 60000 0 > keys9.bin      # about 12 ms per key
./keygen_10 25000 0 > keys10.bin    # about 46 ms per key
python3 falcon_realkeys.py keys9.bin keys10.bin
```
