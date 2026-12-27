#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
#include <time.h>
#include "dcla_ai_64bit.h"

static void run_vectors(int mode, const char *label) {
    const uint64_t W[4] = {
        0x0000e66600003333ULL, 0xffffe6660000199aULL,
        0x0000199a00000cccULL, 0x0000ccccffffcccdULL
    };
    const uint64_t B[4] = {
        0x0000800000000000ULL, 0x0000000000004000ULL,
        0x00000000ffffc000ULL, 0x0000800000000000ULL
    };
    const uint64_t U[4][2] = {
        {0x00018000ffff0000ULL, 0xffff40000000c000ULL},
        {0x0000c00000014000ULL, 0x00004000ffff8000ULL},
        {0xfffe800000008000ULL, 0x0001800000000000ULL},
        {0x00000000fffec000ULL, 0x0000c00000010000ULL}
    };
    uint64_t state[2] = {0, 0};
    uint64_t next[2]  = {0, 0};
    int overflows = 0;

    printf("=== mode=%d (%s) ===\n", mode, label);
    for (int t = 0; t < 4; ++t) {
        int act = dcla64_step(2, 2, W, B, state, next, U[t], mode, &overflows);
        printf("mode=%d tick=%d z0=0x%016" PRIx64 " z1=0x%016" PRIx64 " act=%d\n",
               mode, t, state[0], state[1], act);
    }

    const int N = 1000000;
    struct timespec t0, t1;
    uint64_t sink = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int k = 0; k < N; ++k) {
        dcla64_step(2, 2, W, B, state, next, U[k & 3], mode, &overflows);
        sink ^= state[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("bench mode=%d (2x2, %d ticks): %.4f us/tick (%.0f ticks/sec) sink=0x%016" PRIx64 " ov=%d\n",
           mode, N, (sec * 1e6) / N, (double)N / sec, sink, overflows);
}

static void bench_8x8(void) {
    uint64_t W[64], B[64], state[8], next[8], u[8];
    for (int i = 0; i < 64; ++i) {
        W[i] = (i % 9 == 0) ? 0x0000800000001000ULL : 0;
        B[i] = (i % 9 == 0) ? 0x0000400000000000ULL : 0;
    }
    for (int i = 0; i < 8; ++i) {
        state[i] = 0;
        u[i] = 0x0000c000ffff8000ULL;
    }
    int overflows = 0;
    const int N = 500000;
    struct timespec t0, t1;
    uint64_t sink = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int k = 0; k < N; ++k) {
        dcla64_step(8, 8, W, B, state, next, u, 1, &overflows);
        sink ^= state[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("bench 8x8 sparse (%d ticks): %.4f us/tick (%.0f ticks/sec) sink=0x%016" PRIx64 " ov=%d\n",
           N, (sec * 1e6) / N, (double)N / sec, sink, overflows);
}

int main(void) {
    run_vectors(0, "linear");
    run_vectors(1, "pw_tanh_q16");
    bench_8x8();
    return 0;
}
