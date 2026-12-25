#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "dcp_inference.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint8_t *read_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (n != (size_t)sz) { free(buf); return NULL; }
    *out_len = n;
    return buf;
}

static void bench_one(const char *label, const char *path, int ticks) {
    size_t len = 0;
    uint8_t *data = read_file(path, &len);
    if (!data) {
        printf("failed to read %s\n", path);
        return;
    }
    static dcp_unit_t unit;
    int rc = dcp_load_params(&unit, data, len);
    free(data);
    if (rc != 0) {
        printf("dcp_load_params(%s) failed: %d\n", path, rc);
        return;
    }
    uint8_t init[DCP_STATE_SIZE];
    for (int i = 0; i < DCP_STATE_SIZE; i++) init[i] = (uint8_t)(((i % 16) << 2) | (1 + (i % 3)));
    dcp_unit_reset(&unit, init);

    uint8_t inputs[DCP_INPUT_CHANNELS];
    uint8_t outputs[DCP_OUTPUT_CHANNELS];
    uint32_t sink = 0;

    for (int t = 0; t < 100; t++) {
        for (int c = 0; c < DCP_INPUT_CHANNELS; c++) inputs[c] = (uint8_t)((((t + c) & 15) << 2) | (1 + (c % 3)));
        dcp_step(&unit, inputs, outputs);
    }

    double t0 = now_sec();
    for (int t = 0; t < ticks; t++) {
        for (int c = 0; c < DCP_INPUT_CHANNELS; c++) inputs[c] = (uint8_t)((((t + c) & 15) << 2) | (1 + (c % 3)));
        dcp_step(&unit, inputs, outputs);
        sink += outputs[0];
    }
    double dt = now_sec() - t0;
    double us = (dt / ticks) * 1e6;
    double tps = ticks / dt;
    printf("%-12s: %7.3f us/tick  (%10.0f ticks/sec)  sink=%u\n", label, us, tps, sink);
}

int main(int argc, char **argv) {
    /* Verify CRC test vectors per SPEC v1.0 section 7.4 */
    const uint8_t *cv = (const uint8_t *)"123456789";
    printf("CRC32('123456789')     = 0x%08X (expected 0xCBF43926)\n", dcp_crc32(cv, 9));
    printf("CRC16-CCITT('123456789') = 0x%04X (expected 0x29B1)\n", dcp_crc16_ccitt(cv, 9));

    /* Optional verification mode: --verify <dcp> <init_state_bin> <inputs_bin> <outputs_bin> <final_state_bin> <ticks> */
    if (argc >= 8 && argv[1][0] == '-' && argv[1][1] == 'v') {
        size_t plen = 0, ilen = 0, inlen = 0, olen = 0;
        uint8_t *pdata = read_file(argv[2], &plen);
        uint8_t *idata = read_file(argv[3], &ilen);
        uint8_t *indata = read_file(argv[4], &inlen);
        int ticks = atoi(argv[6]);
        static dcp_unit_t u;
        if (!pdata || !idata || !indata || dcp_load_params(&u, pdata, plen) != 0) {
            fprintf(stderr, "verify load error\n");
            return 2;
        }
        dcp_unit_reset(&u, idata);
        FILE *f_out = fopen(argv[5], "wb");
        FILE *f_st  = fopen(argv[7], "wb");
        uint8_t out[DCP_OUTPUT_CHANNELS];
        for (int t = 0; t < ticks; t++) {
            dcp_step(&u, indata + t * DCP_INPUT_CHANNELS, out);
            fwrite(out, 1, DCP_OUTPUT_CHANNELS, f_out);
            fwrite(u.state, 1, DCP_STATE_SIZE, f_st);
        }
        fclose(f_out);
        fclose(f_st);
        free(pdata); free(idata); free(indata);
        (void)olen;
        return 0;
    }

    bench_one("example.dcp", "params/example.dcp", 100000);
    bench_one("trained.dcp", "params/trained.dcp", 100000);
    return 0;
}
