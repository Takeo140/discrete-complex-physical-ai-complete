/* Single-header C99 reference engine for DCLA-AI-64 v2.0.
 *
 * Word layout (uint64_t):
 *   bits [63:32] = re (signed int32 Q16.16)
 *   bits [31:0]  = im (signed int32 Q16.16)
 *
 * Arithmetic:
 *   Saturating signed 64-bit fixed-point MAC (no wraparound).
 *   Optional pure-integer piecewise-linear soft saturation (nonlinear_mode = 1).
 *   Bit-exact parity with dcla_ai_64bit.py across both modes (0 = linear, 1 = pw_tanh_q16).
 */
#ifndef DCLA_AI_64BIT_H
#define DCLA_AI_64BIT_H

#include <stdint.h>
#include <stddef.h>

#define DCLA64_FRAC_BITS 16
#define DCLA64_ONE_Q16   ((int32_t)(1 << DCLA64_FRAC_BITS))
#define DCLA64_TWO_Q16   ((int32_t)(2 * DCLA64_ONE_Q16))

static inline int32_t dcla64_sat32(int64_t x) {
    if (x < (int64_t)INT32_MIN) return INT32_MIN;
    if (x > (int64_t)INT32_MAX) return INT32_MAX;
    return (int32_t)x;
}

static inline int64_t dcla64_sat64_add(int64_t a, int64_t b) {
    if (b > 0 && a > INT64_MAX - b) return INT64_MAX;
    if (b < 0 && a < INT64_MIN - b) return INT64_MIN;
    return a + b;
}

static inline int64_t dcla64_sat64_sub(int64_t a, int64_t b) {
    if (b < 0 && a > INT64_MAX + b) return INT64_MAX;
    if (b > 0 && a < INT64_MIN + b) return INT64_MIN;
    return a - b;
}

static inline uint64_t dcla64_pack(int32_t re_q16, int32_t im_q16) {
    return ((uint64_t)(uint32_t)re_q16 << 32) | (uint64_t)(uint32_t)im_q16;
}

static inline void dcla64_unpack(uint64_t w, int32_t *re_q16, int32_t *im_q16) {
    *re_q16 = (int32_t)(uint32_t)(w >> 32);
    *im_q16 = (int32_t)(uint32_t)(w & 0xFFFFFFFFu);
}

static inline int32_t dcla64_pw_tanh_q16(int32_t x) {
    int neg = (x < 0);
    int64_t ax = neg ? -(int64_t)x : (int64_t)x;
    int64_t y;
    if (ax <= DCLA64_ONE_Q16) {
        y = ax;
    } else if (ax <= DCLA64_TWO_Q16) {
        y = DCLA64_ONE_Q16 + ((ax - DCLA64_ONE_Q16) >> 1);
    } else {
        y = DCLA64_ONE_Q16 + (DCLA64_ONE_Q16 >> 1) + ((ax - DCLA64_TWO_Q16) >> 3);
        if (y > DCLA64_TWO_Q16) y = DCLA64_TWO_Q16;
    }
    return (int32_t)(neg ? -y : y);
}

static inline int64_t dcla64_asr_floor16(int64_t s) {
    const int64_t denom = (int64_t)1 << DCLA64_FRAC_BITS;
    if (s >= 0) return s / denom;
    return -((-s + (denom - 1)) / denom);
}

static inline uint64_t dcla64_round_shift_sat(
    int64_t acc_re, int64_t acc_im, int nonlinear_mode, int *overflow_count
) {
    int64_t bias = (int64_t)1 << (DCLA64_FRAC_BITS - 1);
    int64_t r = dcla64_asr_floor16(dcla64_sat64_add(acc_re, bias));
    int64_t i = dcla64_asr_floor16(dcla64_sat64_add(acc_im, bias));
    if (r < (int64_t)INT32_MIN || r > (int64_t)INT32_MAX ||
        i < (int64_t)INT32_MIN || i > (int64_t)INT32_MAX) {
        if (overflow_count) (*overflow_count)++;
    }
    int32_t re32 = dcla64_sat32(r);
    int32_t im32 = dcla64_sat32(i);
    if (nonlinear_mode == 1) {
        re32 = dcla64_pw_tanh_q16(re32);
        im32 = dcla64_pw_tanh_q16(im32);
    }
    return dcla64_pack(re32, im32);
}

static inline int dcla64_step(
    size_t n_state,
    size_t n_input,
    const uint64_t *W,
    const uint64_t *B,
    uint64_t *state,
    uint64_t *scratch_next,
    const uint64_t *inputs,
    int nonlinear_mode,
    int *overflow_count
) {
    int activity = 0;
    for (size_t i = 0; i < n_state; ++i) {
        int64_t acc_re = 0;
        int64_t acc_im = 0;
        const uint64_t *row_w = W + i * n_state;
        for (size_t j = 0; j < n_state; ++j) {
            uint64_t w = row_w[j];
            uint64_t z = state[j];
            if (w == 0 || z == 0) continue;
            int32_t wr, wi, zr, zi;
            dcla64_unpack(w, &wr, &wi);
            dcla64_unpack(z, &zr, &zi);
            int64_t pr = dcla64_sat64_sub((int64_t)wr * zr, (int64_t)wi * zi);
            int64_t pi = dcla64_sat64_add((int64_t)wr * zi, (int64_t)wi * zr);
            acc_re = dcla64_sat64_add(acc_re, pr);
            acc_im = dcla64_sat64_add(acc_im, pi);
            activity++;
        }
        const uint64_t *row_b = B + i * n_input;
        for (size_t c = 0; c < n_input; ++c) {
            uint64_t b = row_b[c];
            uint64_t u = inputs[c];
            if (b == 0 || u == 0) continue;
            int32_t br, bi, ur, ui;
            dcla64_unpack(b, &br, &bi);
            dcla64_unpack(u, &ur, &ui);
            int64_t pr = dcla64_sat64_sub((int64_t)br * ur, (int64_t)bi * ui);
            int64_t pi = dcla64_sat64_add((int64_t)br * ui, (int64_t)bi * ur);
            acc_re = dcla64_sat64_add(acc_re, pr);
            acc_im = dcla64_sat64_add(acc_im, pi);
            activity++;
        }
        scratch_next[i] = dcla64_round_shift_sat(acc_re, acc_im, nonlinear_mode, overflow_count);
    }
    for (size_t i = 0; i < n_state; ++i) {
        state[i] = scratch_next[i];
    }
    return activity;
}

#endif /* DCLA_AI_64BIT_H */
