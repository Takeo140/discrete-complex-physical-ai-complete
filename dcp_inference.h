/*
 * dcp_inference.h - Single-header pure-C99 inference engine for DCP1 (SPEC v1.0)
 *
 * Properties:
 *   - Zero floating-point arithmetic, zero division, zero atan2
 *   - Exact bit-for-bit parity with SPEC_v1.0.md and reference model.py
 *   - Fixed 16,532-byte DCP1 binary loader with IEEE CRC-32 verification
 *   - Apache-2.0 License
 */

#ifndef DCP_INFERENCE_H
#define DCP_INFERENCE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DCP_PHASES          16
#define DCP_AMPLITUDES      4
#define DCP_STATE_SIZE      256
#define DCP_FAN_IN          32
#define DCP_INPUT_CHANNELS  32
#define DCP_OUTPUT_CHANNELS 32
#define DCP_HEADER_SIZE     20
#define DCP_PAYLOAD_SIZE    16512
#define DCP_FILE_SIZE       (DCP_HEADER_SIZE + DCP_PAYLOAD_SIZE)
#define DCP_FRAME_FULL_SIZE 205
#define DCP_FORMAT_VERSION  1

/* Fixed integer unit vectors (SPEC v1.0 section 4.1) */
static const int16_t DCP_UNIT_I[16] = {
     256,  237,  181,   98,    0,  -98, -181, -237,
    -256, -237, -181,  -98,    0,   98,  181,  237
};
static const int16_t DCP_UNIT_Q[16] = {
       0,   98,  181,  237,  256,  237,  181,   98,
       0,  -98, -181, -237, -256, -237, -181,  -98
};

/* Fixed-point tangent boundaries scaled by 2^20 (SPEC v1.0 section 5.2) */
static const int64_t DCP_TAN_BOUNDARIES[4] = {
    208575LL, 700636LL, 1569305LL, 5271548LL
};

typedef struct {
    uint8_t sources[DCP_STATE_SIZE][DCP_FAN_IN];
    uint8_t weights[DCP_STATE_SIZE][DCP_FAN_IN];
    uint8_t input_target[DCP_INPUT_CHANNELS];
    uint8_t input_weight[DCP_INPUT_CHANNELS];
    uint8_t output_source[DCP_OUTPUT_CHANNELS];
    uint8_t output_weight[DCP_OUTPUT_CHANNELS];
    uint8_t gain_shift;
    /* Pre-indexed compact active input/connection tables for max speed */
    uint8_t active_conn_count[DCP_STATE_SIZE];
    uint8_t active_in_count[DCP_STATE_SIZE];
    uint8_t active_in_ch[DCP_STATE_SIZE][DCP_INPUT_CHANNELS];
    uint8_t active_in_phase[DCP_STATE_SIZE][DCP_INPUT_CHANNELS];
    uint8_t active_in_amp[DCP_STATE_SIZE][DCP_INPUT_CHANNELS];
    /* Pre-unpacked recurrent slots (only non-zero weight_amp) */
    uint8_t r_src[DCP_STATE_SIZE][DCP_FAN_IN];
    uint8_t r_phase[DCP_STATE_SIZE][DCP_FAN_IN];
    uint8_t r_amp[DCP_STATE_SIZE][DCP_FAN_IN];
    uint8_t r_delay[DCP_STATE_SIZE][DCP_FAN_IN];
} dcp_params_t;

typedef struct {
    dcp_params_t params;
    uint8_t state[DCP_STATE_SIZE];
    uint8_t previous[DCP_STATE_SIZE];
} dcp_unit_t;

static inline uint16_t dcp_read_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t dcp_read_le32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline uint32_t dcp_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1U);
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

static inline uint16_t dcp_crc16_ccitt(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFFU;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        for (int b = 0; b < 8; b++) {
            if (crc & 0x8000U) {
                crc = (uint16_t)((crc << 1) ^ 0x1021U);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

static inline uint8_t dcp_quantize_vector_int(int32_t i_val, int32_t q_val, uint8_t gain_shift) {
    int64_t i64 = (int64_t)i_val;
    int64_t q64 = (int64_t)q_val;
    int64_t mag_sq = i64 * i64 + q64 * q64;

    int64_t t0 = (int64_t)(128 << gain_shift);
    if (mag_sq < t0 * t0) {
        return 0;
    }
    int64_t t1 = (int64_t)(384 << gain_shift);
    int64_t t2 = (int64_t)(640 << gain_shift);
    uint8_t amp;
    if (mag_sq < t1 * t1) {
        amp = 1;
    } else if (mag_sq < t2 * t2) {
        amp = 2;
    } else {
        amp = 3;
    }

    int64_t ai = (i64 < 0) ? -i64 : i64;
    int64_t aq = (q64 < 0) ? -q64 : q64;
    int64_t sq = aq << 20;
    uint8_t s;
    if (sq < ai * DCP_TAN_BOUNDARIES[0]) {
        s = 0;
    } else if (sq < ai * DCP_TAN_BOUNDARIES[1]) {
        s = 1;
    } else if (sq < ai * DCP_TAN_BOUNDARIES[2]) {
        s = 2;
    } else if (sq < ai * DCP_TAN_BOUNDARIES[3]) {
        s = 3;
    } else {
        s = 4;
    }

    uint8_t phase;
    if (i_val >= 0) {
        phase = (q_val >= 0) ? s : (uint8_t)((16U - s) & 0x0FU);
    } else {
        phase = (q_val >= 0) ? (uint8_t)((8U - s) & 0x0FU) : (uint8_t)((8U + s) & 0x0FU);
    }
    return (uint8_t)((phase << 2) | amp);
}

static inline void dcp_unit_reset(dcp_unit_t *unit, const uint8_t *initial_state) {
    if (initial_state != NULL) {
        memcpy(unit->state, initial_state, DCP_STATE_SIZE);
        memcpy(unit->previous, initial_state, DCP_STATE_SIZE);
    } else {
        memset(unit->state, 0, DCP_STATE_SIZE);
        memset(unit->previous, 0, DCP_STATE_SIZE);
    }
}

/* Return 0 on success, negative on validation/CRC error */
static inline int dcp_load_params(dcp_unit_t *unit, const uint8_t *data, size_t len) {
    if (unit == NULL || data == NULL || len != DCP_FILE_SIZE) {
        return -1;
    }
    if (memcmp(data, "DCP1", 4) != 0) {
        return -2;
    }
    if (data[4] != DCP_FORMAT_VERSION) {
        return -3;
    }
    if (dcp_read_le16(data + 5) != DCP_STATE_SIZE ||
        data[7] != DCP_FAN_IN ||
        data[8] != DCP_INPUT_CHANNELS ||
        data[9] != DCP_OUTPUT_CHANNELS ||
        data[10] > 7) {
        return -4;
    }
    uint32_t payload_len = dcp_read_le32(data + 12);
    uint32_t expected_crc = dcp_read_le32(data + 16);
    if (payload_len != DCP_PAYLOAD_SIZE) {
        return -5;
    }
    const uint8_t *payload = data + DCP_HEADER_SIZE;
    if (dcp_crc32(payload, DCP_PAYLOAD_SIZE) != expected_crc) {
        return -6;
    }

    dcp_params_t *p = &unit->params;
    memset(p, 0, sizeof(*p));
    p->gain_shift = data[10];

    size_t offset = 0;
    for (int i = 0; i < DCP_STATE_SIZE; i++) {
        memcpy(p->sources[i], payload + offset, DCP_FAN_IN);
        offset += DCP_FAN_IN;
    }
    for (int i = 0; i < DCP_STATE_SIZE; i++) {
        memcpy(p->weights[i], payload + offset, DCP_FAN_IN);
        offset += DCP_FAN_IN;
        uint8_t cnt = 0;
        for (int j = 0; j < DCP_FAN_IN; j++) {
            uint8_t w = p->weights[i][j];
            uint8_t wa = (uint8_t)((w >> 4) & 0x07U);
            if (wa != 0) {
                p->r_src[i][cnt] = p->sources[i][j];
                p->r_phase[i][cnt] = (uint8_t)(w & 0x0FU);
                p->r_amp[i][cnt] = wa;
                p->r_delay[i][cnt] = (uint8_t)((w >> 7) & 0x01U);
                cnt++;
            }
        }
        p->active_conn_count[i] = cnt;
    }
    for (int ch = 0; ch < DCP_INPUT_CHANNELS; ch++) {
        uint8_t target = payload[offset++];
        uint8_t w = payload[offset++];
        p->input_target[ch] = target;
        p->input_weight[ch] = w;
        uint8_t wa = (uint8_t)((w >> 4) & 0x07U);
        if (wa != 0) {
            uint8_t k = p->active_in_count[target]++;
            p->active_in_ch[target][k] = (uint8_t)ch;
            p->active_in_phase[target][k] = (uint8_t)(w & 0x0FU);
            p->active_in_amp[target][k] = wa;
        }
    }
    for (int ch = 0; ch < DCP_OUTPUT_CHANNELS; ch++) {
        p->output_source[ch] = payload[offset++];
        p->output_weight[ch] = payload[offset++];
    }

    dcp_unit_reset(unit, NULL);
    return 0;
}

static inline void dcp_step(
    dcp_unit_t *unit,
    const uint8_t inputs[DCP_INPUT_CHANNELS],
    uint8_t outputs[DCP_OUTPUT_CHANNELS]
) {
    const dcp_params_t *p = &unit->params;
    const uint8_t *curr = unit->state;
    const uint8_t *prev = unit->previous;
    uint8_t next[DCP_STATE_SIZE];
    uint8_t shift = p->gain_shift;

    for (int t = 0; t < DCP_STATE_SIZE; t++) {
        uint8_t rc = p->active_conn_count[t];
        uint8_t ic = p->active_in_count[t];
        if ((rc | ic) == 0) {
            next[t] = 0;
            continue;
        }
        int32_t acc_i = 0;
        int32_t acc_q = 0;
        for (uint8_t j = 0; j < rc; j++) {
            uint8_t src = p->r_src[t][j];
            uint8_t code = (p->r_delay[t][j] ? prev : curr)[src];
            uint8_t s_amp = code & 0x03U;
            if (s_amp == 0) {
                continue;
            }
            uint8_t phase = (uint8_t)(((code >> 2) + p->r_phase[t][j]) & 0x0FU);
            int32_t mag = (int32_t)(s_amp * p->r_amp[t][j]);
            acc_i += (int32_t)DCP_UNIT_I[phase] * mag;
            acc_q += (int32_t)DCP_UNIT_Q[phase] * mag;
        }
        for (uint8_t j = 0; j < ic; j++) {
            uint8_t ch = p->active_in_ch[t][j];
            uint8_t code = inputs[ch];
            uint8_t s_amp = code & 0x03U;
            if (s_amp == 0) {
                continue;
            }
            uint8_t phase = (uint8_t)(((code >> 2) + p->active_in_phase[t][j]) & 0x0FU);
            int32_t mag = (int32_t)(s_amp * p->active_in_amp[t][j]);
            acc_i += (int32_t)DCP_UNIT_I[phase] * mag;
            acc_q += (int32_t)DCP_UNIT_Q[phase] * mag;
        }
        next[t] = dcp_quantize_vector_int(acc_i, acc_q, shift);
    }

    memcpy(unit->previous, curr, DCP_STATE_SIZE);
    memcpy(unit->state, next, DCP_STATE_SIZE);

    for (int ch = 0; ch < DCP_OUTPUT_CHANNELS; ch++) {
        uint8_t w = p->output_weight[ch];
        uint8_t wa = (uint8_t)((w >> 4) & 0x07U);
        uint8_t code = unit->state[p->output_source[ch]];
        uint8_t amp = code & 0x03U;
        if (wa == 0 || amp == 0) {
            outputs[ch] = 0;
        } else {
            uint8_t phase = (uint8_t)(((code >> 2) + (w & 0x0FU)) & 0x0FU);
            outputs[ch] = (uint8_t)((phase << 2) | amp);
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* DCP_INFERENCE_H */
