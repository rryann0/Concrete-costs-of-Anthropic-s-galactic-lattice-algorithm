/* Trace every candidate pair in PQClean's reference Falcon key generation (patched by trace_patch.py).

   For each candidate the loop draws, write one record: key index, the check that rejected it (or acceptance),
   the NTRUSolve step that failed, the squared norm of (f, g), and
       S = (1/n) * sum_j ln(|f(z_j)|^2 + |g(z_j)|^2) - ln q
   over the n complex embeddings z_j. Corollary 13.8's hypothesis Nm(f f* + g g*)^(1/n) < q is S < 0, and
   nd(R(f, g))/sqrt(q) = exp(S/2). Candidates that pass both norm checks are also written with f and g.
   Seeding is the same as keygen_dump.c, so the accepted keys are the same keys.

   usage: ./trace_N count start outprefix   (writes outprefix.rec and outprefix.dump) */
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "inner.h"
#if LOGN == 9
#define KEYGEN PQCLEAN_FALCON512_CLEAN_keygen
#define TMPSZ FALCON_KEYGEN_TEMP_9
#else
#define KEYGEN PQCLEAN_FALCON1024_CLEAN_keygen
#define TMPSZ FALCON_KEYGEN_TEMP_10
#endif
#define NMAX 1024

static FILE *frec, *fdump;
static uint32_t cur_index;
static double complex twist[NMAX], root[NMAX];

static void setup(size_t n) {
    for (size_t k = 0; k < n; k++) {
        twist[k] = cexp(I * M_PI * (double)k / (double)n);        /* zeta^k, zeta = exp(i pi / n) */
        root[k] = cexp(-2.0 * I * M_PI * (double)k / (double)n);  /* DFT roots */
    }
}

/* In-place radix-2 DFT; after the twist, entry j is the value at an odd power of zeta. */
static void dft(double complex *a, size_t n) {
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { double complex t = a[i]; a[i] = a[j]; a[j] = t; }
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        size_t step = n / len;
        for (size_t i = 0; i < n; i += len) {
            for (size_t k = 0; k < len / 2; k++) {
                double complex u = a[i + k], v = a[i + k + len / 2] * root[k * step];
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
            }
        }
    }
}

void trace_candidate(int stage, int reason, const int8_t *f, const int8_t *g, unsigned logn) {
    size_t n = (size_t)1 << logn;
    double complex F[NMAX], G[NMAX];
    uint32_t sq = 0;
    for (size_t k = 0; k < n; k++) {
        F[k] = f[k] * twist[k];
        G[k] = g[k] * twist[k];
        sq += (uint32_t)(f[k] * f[k] + g[k] * g[k]);
    }
    dft(F, n);
    dft(G, n);
    double s = 0.0;
    for (size_t j = 0; j < n; j++) {
        double a = creal(F[j]) * creal(F[j]) + cimag(F[j]) * cimag(F[j])
                 + creal(G[j]) * creal(G[j]) + cimag(G[j]) * cimag(G[j]);
        s += log(a);
    }
    double S = s / (double)n - log(12289.0);
    uint8_t st = (uint8_t)stage, rs = (uint8_t)reason;
    fwrite(&cur_index, 4, 1, frec);
    fwrite(&st, 1, 1, frec);
    fwrite(&rs, 1, 1, frec);
    fwrite(&sq, 4, 1, frec);
    fwrite(&S, 8, 1, frec);
    if (stage >= 3) {
        fwrite(&cur_index, 4, 1, fdump);
        fwrite(&st, 1, 1, fdump);
        fwrite(&rs, 1, 1, fdump);
        fwrite(f, 1, n, fdump);
        fwrite(g, 1, n, fdump);
    }
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s count start outprefix\n", argv[0]);
        return 1;
    }
    long count = atol(argv[1]), start = atol(argv[2]);
    char path[4096];
    snprintf(path, sizeof path, "%s.rec", argv[3]);
    frec = fopen(path, "wb");
    snprintf(path, sizeof path, "%s.dump", argv[3]);
    fdump = fopen(path, "wb");
    if (!frec || !fdump) {
        perror("fopen");
        return 1;
    }
    setup((size_t)1 << LOGN);
    union { uint8_t b[TMPSZ]; uint64_t a; fpr c; } tmp;
    int8_t f[1024], g[1024], F[1024];
    uint16_t h[1024];
    for (long i = 0; i < count; i++) {
        /* same seed as keygen_dump.c: "falcon-cor13.8" || 0x00 || logn || index (8 bytes, little-endian) */
        unsigned char seed[24] = "falcon-cor13.8";
        inner_shake256_context rng;
        seed[15] = (unsigned char)LOGN;
        for (int b = 0; b < 8; b++) seed[16 + b] = (unsigned char)(((uint64_t)(start + i)) >> (8 * b));
        cur_index = (uint32_t)(start + i);
        inner_shake256_init(&rng);
        inner_shake256_inject(&rng, seed, sizeof seed);
        inner_shake256_flip(&rng);
        KEYGEN(&rng, f, g, F, NULL, h, LOGN, tmp.b);
        inner_shake256_ctx_release(&rng);
    }
    fclose(frec);
    fclose(fdump);
    return 0;
}
