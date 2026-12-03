/* Generate genuine Falcon keys with PQClean's reference key generation (all checks: parity,
   norm, Gram-Schmidt norm, invertibility mod q, NTRUSolve) and write f, g as int8. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "inner.h"
#include "randombytes.h"
#if LOGN == 9
#define KEYGEN PQCLEAN_FALCON512_CLEAN_keygen
#define TMPSZ FALCON_KEYGEN_TEMP_9
#else
#define KEYGEN PQCLEAN_FALCON1024_CLEAN_keygen
#define TMPSZ FALCON_KEYGEN_TEMP_10
#endif
int main(int argc, char **argv) {
    long count = atol(argv[1]);
    long start = argc > 2 ? atol(argv[2]) : 0;
    const size_t n = (size_t)1 << LOGN;
    union { uint8_t b[TMPSZ]; uint64_t a; fpr c; } tmp;
    int8_t f[1024], g[1024], F[1024];
    uint16_t h[1024];
    for (long i = 0; i < count; i++) {
        /* deterministic seeding: SHAKE256 of the 24-byte seed
           "falcon-cor13.8" (14 bytes) || 0x00 || logn (1 byte) || index (8 bytes, little-endian) */
        unsigned char seed[24] = "falcon-cor13.8";
        inner_shake256_context rng;
        seed[15] = (unsigned char)LOGN;
        for (int b = 0; b < 8; b++) seed[16 + b] = (unsigned char)(((uint64_t)(start + i)) >> (8 * b));
        inner_shake256_init(&rng);
        inner_shake256_inject(&rng, seed, sizeof seed);
        inner_shake256_flip(&rng);
        KEYGEN(&rng, f, g, F, NULL, h, LOGN, tmp.b);
        inner_shake256_ctx_release(&rng);
        fwrite(f, 1, n, stdout);
        fwrite(g, 1, n, stdout);
        fflush(stdout);
    }
    return 0;
}
