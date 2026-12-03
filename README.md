# Concrete costs of Anthropic's galactic lattice algorithm

Scripts behind the technical note of the same name. They analyse Paper 1 of
[anthropics/formal-math, `lattices/`](https://github.com/anthropics/formal-math/tree/main/lattices)
(commit `6bb031d`): lower bounds on the work of its quasi-polynomial quantum algorithm, the first ring
degrees those bounds do not exclude against lattice reduction, and Corollary 13.8 on genuine Falcon keys.

Requires Python 3 with numpy; the Falcon key generator needs gcc and a checkout of
[PQClean](https://github.com/PQClean/PQClean). The keys in the note were generated at PQClean commit
`0586a824fc0d49df0b6b6e9179d8d15d06d0974f` (2026-08-04).

| Script | Produces |
| --- | --- |
| `bounds_v5.py` | The lower bound C_M ≥ 93.69 and every galactic floor (sampling instance, largest form, all forms), first degree not excluded against the primal core-SVP model, and the β-ceiling |
| `bounds_v4.py` | Lattice-reduction rows for each family, and the (Large modulus) onsets with their case check |
| `bounds_v3.py` | Certificate sizes |
| `modulus_check.py` | Cost at five moduli up to 2^n for square, equal-width instances |
| `crossover_v2.py`, `frontier.py`, `mldsa.py` | Lattice-reduction baselines and their validation (imported by the above) |
| `keygen_dump.c` | Genuine Falcon keys from PQClean's reference key generation, seeded deterministically |
| `falcon_realkeys.py` | Share of genuine keys meeting Corollary 13.8; exact integer field norms near the threshold |
| `falcon_witness.py` | Explicit qualifying keys (by index), checked with exact integer arithmetic |
| `falcon_filters.py` | Separate effect of Falcon's two norm checks |
| `trace_patch.py`, `keygen_trace.c` | The same key generation with every candidate traced: the check that rejected it, the NTRUSolve step that failed, and Corollary 13.8's statistic |
| `falcon_gap.py` | Share of traced candidates meeting Corollary 13.8 after each check, and among the pairs rejected after both norm checks |
| `falcon_sim.py`, `falcon_sim2.py`, `falcon_check.py` | First-draft simulation of norm-accepted pairs |

`crossover.py`, `layers.py`, `ntru_layers.py` and `bigq_check.py` belong to earlier drafts and are superseded.

## Rerunning

```sh
python3 bounds_v5.py
python3 bounds_v4.py          # (Large modulus) onsets at the end of its output
python3 bounds_v3.py          # certificate sizes at the end of its output
python3 modulus_check.py
python3 falcon_filters.py 200000
```

Genuine Falcon keys. Key `i` is generated from SHAKE256 of a 24-byte seed: the 14 ASCII bytes
`falcon-cor13.8`, one zero byte, one byte logn (9 or 10), then `i` as 8 bytes little-endian. Reruns are
therefore identical, and `key92.bin` below hashes to the SHA-256 prefix given for key 92 in the note:

```sh
git clone https://github.com/PQClean/PQClean.git && git -C PQClean checkout 0586a824fc0d49df0b6b6e9179d8d15d06d0974f
P=$PWD/PQClean
for L in 9 10; do
  D=$P/crypto_sign/falcon-$((L == 9 ? 512 : 1024))/clean
  gcc -O3 -DLOGN=$L -I$D -I$P/common keygen_dump.c $D/keygen.c $D/fft.c $D/fpr.c $D/codec.c \
      $D/common.c $D/rng.c $D/sign.c $D/vrfy.c $P/common/fips202.c $P/common/randombytes.c -o keygen_$L -lm
done
./keygen_9 60000 0 > keys9.bin      # about 12 ms per key
./keygen_10 25000 0 > keys10.bin    # about 46 ms per key
python3 falcon_realkeys.py keys9.bin keys10.bin
python3 falcon_witness.py keys9.bin keys10.bin
./keygen_9 1 92 > key92.bin        # any single key, regenerated from its index alone
```

Every candidate traced. `trace_patch.py` writes a copy of PQClean's `keygen.c` that reports each candidate
pair, and the hooks leave the random stream alone, so the accepted keys are exactly the keys above
(`falcon_gap.py` checks this):

```sh
for L in 9 10; do
  D=$P/crypto_sign/falcon-$((L == 9 ? 512 : 1024))/clean
  python3 trace_patch.py $P $L keygen_traced_$L.c
  gcc -O3 -DLOGN=$L -I$D -I$P/common keygen_trace.c keygen_traced_$L.c $D/fft.c $D/fpr.c $D/codec.c \
      $D/common.c $D/rng.c $D/sign.c $D/vrfy.c $P/common/fips202.c $P/common/randombytes.c -o trace_$L -lm
done
./trace_9 60000 0 tr9               # about 13 ms per key; writes tr9.rec and tr9.dump
./trace_10 25000 0 tr10             # about 37 ms per key
python3 falcon_gap.py 9 keys9.bin tr9
python3 falcon_gap.py 10 keys10.bin tr10
```
