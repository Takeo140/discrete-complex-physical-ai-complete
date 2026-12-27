#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
#include <time.h>
#include "dcla_ai_64bit.h"

int main(void) {
    /* Verify bit-exact match against Python reference vectors */
    const uint64_t W[4] = {
        0x0000e66600003333ULL, 0xffffe6660000199aULL,
        0x0000199a00000cccULL, 0x0000ccccffffcccdULL
    };
    const uint64_t B[4] = {
        0x0000800000000000ULL, 0x0000000000004000ULL,
        0x00000000ffffc000ULL, 0x0000800000000000ULL
    };
    const uint64_t U[4][2] = {
        {0x00010000ffff8000ULL, 0xffff80000000c000ULL},
        {0x0000800000008000ULL, 0x00004000ffffc000ULL},
        {0xffff400000004000ULL, 0x0001000000000000ULL},
        {0x00000000ffff0000ULL, 0x0000800000008000ULL}
    };
    uint64_t state[2] = {0, 0};
    uint64_t next[2]  = {0, 0};
    int overflows = 0;

    printf("=== DCLA-AI-64 C99 Reference Vectors ===\n");
    for (int t = 0; t < 4; ++t) {
        int act = dcla64_step(2, 2, W, B, state, next, U[t], &overflows);
        printf("tick=%d  z0=0x%016" PRIx64 "  z1=0x%016" PRIx64 "  act=%d\n",
               t, state[0], state[1], act);
    }

    /* Speed benchmark: 1,000,000 ticks */
    const int N = 1000000;
    struct timespec t0, t1;
    uint64_t sink = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int k = 0; k < N; ++k) {
        dcla64_step(2, 2, W, B, state, next, U[k & 3], &overflows);
        sink ^= state[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    double us = (sec * 1e6) / (double)N;
    printf("C99 bench (%d ticks): %.4f us/tick (%.0f ticks/sec)  sink=0x%016" PRIx64 "  overflows=%d\n",
           N, us, (double)N / sec, sink, overflows);
    return 0;
}
