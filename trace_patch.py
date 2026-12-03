"""Write a copy of PQClean's Falcon keygen.c with trace hooks.

Every candidate pair (f, g) that the key generation loop draws is reported to trace_candidate() with the
check that rejected it, or with acceptance; an NTRUSolve failure also carries the step that failed. The hooks
only read f and g, and never touch the random stream, so the keys generated are unchanged.

Loop stages: 0 coefficient bound, 1 squared norm, 2 Gram-Schmidt norm, 3 f not invertible mod q,
4 NTRUSolve failed, 5 accepted.
NTRUSolve steps: 1 deepest level (resultants of f and g), 2 intermediate level, 3 binary depth 1,
4 binary depth 0, 5 F or G outside the coefficient bound, 6 NTRU equation check.

usage: python3 trace_patch.py PQCLEAN_DIR LOGN OUTFILE
"""
import pathlib
import re
import sys

pq, logn, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
size = {9: 512, 10: 1024}[logn]
src = pathlib.Path(pq, "crypto_sign", f"falcon-{size}", "clean", "keygen.c").read_text()


def sub(pattern, repl, count):
    """Replace pattern, insisting on exactly `count` matches."""
    global src
    src, k = re.subn(pattern, repl, src)
    if k != count:
        sys.exit(f"pattern matched {k} times, expected {count}: {pattern!r}")


def before(text):
    """Insert text in front of group 2, keeping group 1."""
    return lambda m: m.group(1) + text + m.group(2)


sub(r'(#include "inner.h"\n)',
    lambda m: m.group(1) + "\n/* trace hooks */\n"
    "void trace_candidate(int stage, int reason, const int8_t *f, const int8_t *g, unsigned logn);\n"
    "static int trace_ntru_reason;\n", 1)

# NTRUSolve failure points
sub(r'(if \(!solve_NTRU_deepest\(logn, f, g, tmp\)\) \{\n\s+)(return 0;)', before("trace_ntru_reason = 1; "), 1)
sub(r'(if \(!solve_NTRU_intermediate\(logn, f, g, depth, tmp\)\) \{\n\s+)(return 0;)',
    before("trace_ntru_reason = 2; "), 2)
sub(r'(if \(!solve_NTRU_binary_depth1\(logn, f, g, tmp\)\) \{\n\s+)(return 0;)', before("trace_ntru_reason = 3; "), 1)
sub(r'(if \(!solve_NTRU_binary_depth0\(logn, f, g, tmp\)\) \{\n\s+)(return 0;)', before("trace_ntru_reason = 4; "), 1)
sub(r'(\|\| !poly_big_to_small\(G, tmp \+ n, lim, logn\)\) \{\n\s+)(return 0;)', before("trace_ntru_reason = 5; "), 1)
sub(r'(if \(z != r\) \{\n\s+)(return 0;)', before("trace_ntru_reason = 6; "), 1)

# key generation loop
sub(r'(if \(lim < 0\) \{\n\s+)(continue;)', before("trace_candidate(0, 0, f, g, logn); "), 1)
sub(r'(if \(norm >= 16823\) \{\n\s+)(continue;)', before("trace_candidate(1, 0, f, g, logn); "), 1)
sub(r'(if \(!fpr_lt\(bnorm, fpr_bnorm_max\)\) \{\n\s+)(continue;)', before("trace_candidate(2, 0, f, g, logn); "), 1)
sub(r'(_compute_public\(h2, f, g, logn, \(uint8_t \*\)tmp2\)\) \{\n\s+)(continue;)',
    before("trace_candidate(3, 0, f, g, logn); "), 1)
sub(r'(if \(!solve_NTRU\(logn, F, G, f, g, lim, \(uint32_t \*\)tmp\)\) \{\n\s+)(continue;)',
    before("trace_candidate(4, trace_ntru_reason, f, g, logn); "), 1)
sub(r'(\n\s+)(if \(!solve_NTRU\(logn, F, G, f, g, lim, \(uint32_t \*\)tmp\)\))',
    lambda m: m.group(1) + "trace_ntru_reason = 0;" + m.group(1) + m.group(2), 1)
sub(r'(\* Key pair is generated\.\n\s+\*/\n\s+)(break;)', before("trace_candidate(5, 0, f, g, logn); "), 1)

pathlib.Path(out).write_text(src)
print(f"wrote {out}")
