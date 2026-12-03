"""Which checks of Falcon key generation change the share of pairs meeting Corollary 13.8?

Reads the traces written by keygen_trace.c (one or more chunks, in seed order), checks that the accepted keys
are exactly the keys in KEYS (from keygen_dump.c), and reports the share of candidates meeting the hypothesis
S < 0 at each point of the key generation loop, and among the pairs that pass both norm checks, by what
happened to them next.

usage: python3 falcon_gap.py LOGN KEYS PREFIX [PREFIX ...]
"""
import math
import sys

import numpy as np

REC = np.dtype([("idx", "<u4"), ("stage", "u1"), ("reason", "u1"), ("sq", "<u4"), ("S", "<f8")])
STAGES = {0: "coefficient bound", 1: "squared norm", 2: "Gram-Schmidt norm", 3: "f not invertible mod q",
          4: "NTRUSolve failed", 5: "accepted"}
NTRU_STEPS = {1: "deepest level (resultants)", 2: "intermediate level", 3: "binary depth 1",
              4: "binary depth 0", 5: "F or G outside the coefficient bound", 6: "NTRU equation check"}


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def fisher_two_sided(a, b, c, d):
    """Fisher's exact test for [[a, b], [c, d]]: sum of table probabilities no larger than the observed one."""
    r1, c1, n = a + b, a + c, a + b + c + d
    lo, hi = max(0, c1 - (n - r1)), min(r1, c1)

    def logp(x):
        return (math.lgamma(r1 + 1) - math.lgamma(x + 1) - math.lgamma(r1 - x + 1)
                + math.lgamma(n - r1 + 1) - math.lgamma(c1 - x + 1) - math.lgamma(n - r1 - c1 + x + 1)
                - math.lgamma(n + 1) + math.lgamma(c1 + 1) + math.lgamma(n - c1 + 1))

    obs = logp(a)
    return min(1.0, sum(math.exp(logp(x)) for x in range(lo, hi + 1) if logp(x) <= obs + 1e-9))


def load(prefixes, n):
    rec = np.concatenate([np.fromfile(p + ".rec", dtype=REC) for p in prefixes])
    dump_dt = np.dtype([("idx", "<u4"), ("stage", "u1"), ("reason", "u1"), ("fg", "i1", (2 * n,))])
    dump = np.concatenate([np.fromfile(p + ".dump", dtype=dump_dt) for p in prefixes])
    return rec, dump


def line(label, sel, hyp):
    k, m = int(hyp[sel].sum()), int(sel.sum())
    lo, hi = wilson(k, m)
    print(f"  {label:44} {m:>9,} {k:>7,} {100 * k / m:7.3f}%   {100 * lo:.3f}-{100 * hi:.3f}%")
    return k, m


def main():
    logn, keys_path, prefixes = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    n = 1 << logn
    rec, dump = load(prefixes, n)
    hyp = rec["S"] < 0

    # the accepted keys must be the published keys, in order
    acc = dump[dump["stage"] == 5]
    keys = np.fromfile(keys_path, dtype=np.int8).reshape(-1, 2 * n)
    same = len(acc) == len(keys) and np.array_equal(acc["fg"], keys) and np.array_equal(acc["idx"], np.arange(len(keys)))
    print(f"n = {n}: {len(rec):,} candidates for {len(acc):,} keys; accepted keys identical to {keys_path}: {same}")
    print(f"  dump and trace agree on the pairs past both norm checks: "
          f"{np.array_equal(dump['stage'], rec['stage'][rec['stage'] >= 3])}")
    for i in {512: (61, 92, 43336), 1024: (203, 18846)}[n]:     # the note's witness keys
        sel = (rec["idx"] == i) & (rec["stage"] == 5)
        if sel.any():
            print(f"  key {i}: nd/sqrt(q) = {math.exp(rec['S'][sel][0] / 2):.5f}")

    print("\nShare meeting Corollary 13.8 (S < 0), by how far the candidate got:")
    print(f"  {'':44} {'pairs':>9} {'meet':>7} {'share':>8}   95% interval")
    for st, label in ((0, "every candidate drawn"), (1, "within the coefficient bound"),
                      (2, "passes the squared-norm check"), (3, "passes both norm checks"),
                      (4, "and f invertible mod q"), (5, "accepted keys")):
        line(label, rec["stage"] >= st, hyp)

    print("\nBy the check that stopped the candidate:")
    for st, label in STAGES.items():
        if (rec["stage"] == st).any():
            line(("rejected: " if st < 5 else "") + label, rec["stage"] == st, hyp)

    print("\nPairs that pass both norm checks, by what happened next:")
    post = rec["stage"] >= 3
    line("f not invertible mod q", rec["stage"] == 3, hyp)
    for r, label in NTRU_STEPS.items():
        sel = (rec["stage"] == 4) & (rec["reason"] == r)
        if sel.any():
            line("NTRUSolve: " + label, sel, hyp)
    k_rej, m_rej = line("all rejected after both norm checks", post & (rec["stage"] < 5), hyp)
    k_acc, m_acc = line("accepted", rec["stage"] == 5, hyp)
    p = fisher_two_sided(k_rej, m_rej - k_rej, k_acc, m_acc - k_acc)
    print(f"  Fisher exact test, rejected against accepted: p = {p:.3g}")
    for st in (3, 4):
        k, m = int(hyp[rec["stage"] == st].sum()), int((rec["stage"] == st).sum())
        print(f"  stage {st} against accepted: p = {fisher_two_sided(k, m - k, k_acc, m_acc - k_acc):.3g}")

    print("\nMean S (ln units) after both norm checks:")
    for st in (3, 4, 5):
        s = rec["S"][rec["stage"] == st]
        print(f"  {STAGES[st]:28} {s.mean():+.5f}  (sd {s.std():.5f}, {len(s):,} pairs)")


if __name__ == "__main__":
    main()
