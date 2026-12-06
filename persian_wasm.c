/*
 * PERSIAN386 WebAssembly Engine (freestanding C99, -nostdlib)
 *
 * Exact pure-integer math from persian386.c compiled to ~15 KB wasm32:
 *   - Supports PERSIAN.BIN v1 (11-layer v1 & 15-layer v2-v5)
 *   - Supports PERSIAN.BIN v2 (15-layer v6-v15, dynamic widths up to 64->128->224->352,
 *     residual skips, 4x4 pure-integer self-attention, pure-integer CFG, 64x64 2x SR)
 *
 * Build:
 *   /opt/homebrew/opt/llvm/bin/clang --target=wasm32 -O3 -nostdlib \
 *     -Wl,--no-entry -Wl,--export-dynamic -Wl,--allow-undefined \
 *     persian_wasm.c -o persian386.wasm
 */

#include <stdint.h>
#include <stddef.h>
#include "persian_v3.h"
#include "persian_v4.h"
#include "persian_v5.h"
#include "persian_v6.h"

#define MAX_STEPS  64
#define MAX_LAYERS 15
#define Q8_ONE     256
#define RELU6_MAX  (6 * Q8_ONE)

#define EXPORT(name) __attribute__((export_name(name)))

static void *my_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n--) *d++ = *s++;
    return dst;
}

typedef struct {
    int32_t inv_sqrt_a_t;
    int32_t sqrt_om_a_t;
    int32_t sqrt_a_next;
    int32_t sqrt_om_a_next;
} DDIMStep;

typedef struct {
    uint32_t in_c;
    uint32_t out_c;
    uint32_t has_time;
    uint32_t has_relu6;
    const int32_t *scale_q16;
    const int8_t  *weights;
    const int32_t *bias;
    const int16_t *time_bias;
} ConvLayer;

typedef struct {
    uint32_t in_c;
    uint32_t out_c;
    const int32_t *scale_q16;
    const int8_t  *weights;
    const int32_t *bias;
} Conv1x1;

typedef struct {
    uint32_t  version;
    uint32_t  ddim_steps;
    uint32_t  num_layers;
    uint32_t  cfg_scale_q8;
    uint32_t  flags;
    DDIMStep  sched[MAX_STEPS];
    ConvLayer layers[MAX_LAYERS];
    Conv1x1   attn[4];
    ConvLayer sr[5];
    Conv1x1   attn8[4];
    uint32_t  sr_ddim_steps;
    DDIMStep  sr_sched[MAX_STEPS];
    ConvLayer sr_diff[5];
    ConvLayer esr[9];
} Model;

static Model    g_model;
static ModelV3  g_v3;
static ModelV3  g_v3_bad;
static WorkV3   g_v3_wk;
static ModelV4  g_v4;
static WorkV4   g_v4_wk;
static ModelV5  g_v5;
static WorkV5   g_v5_wk;
static ModelV6  g_v6;
static WorkV6   g_v6_wk;
static uint32_t g_bin_len = 0;
static int32_t  g_cls_id  = 1;

/* 12 MB static buffer for PERSIAN.BIN (covers v1-v4 + Phase-Level Streamed v25 in wasm32) */
static uint8_t g_bin_buf[12 * 1024 * 1024];

/* Static activation buffers (reused by both v1/v2 and v3) */
static int16_t buf_x[3 * 32 * 32];
static int16_t buf_x0[3 * 32 * 32];
static int16_t buf_eps[3 * 32 * 32];
static int16_t buf_eps_u[3 * 32 * 32];
static int16_t buf_sr_in[3 * 64 * 64];
static int16_t buf_sr_x[6 * 64 * 64];
static int16_t buf_s1[64 * 32 * 32];
static int16_t buf_s2[128 * 16 * 16];
static int16_t buf_s3[224 * 8 * 8];
static int16_t g_pool[2 * 64 * 64 * 64]; /* 1 MB contiguous: buf_a (512K) + buf_b (512K) */
#define buf_a g_pool
#define buf_b (g_pool + 64 * 64 * 64)
static int16_t v3_rf_mem[5 * 12 * 32 * 32 + 6144]; /* 132 KB for v3 RF state + NF4 w_tmp */

/* Pure-Integer Gaussian PRNG (xorshift32 + Irwin-Hall n=12) */
static uint32_t rng_state = 0x12345678u;

static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static int16_t rand_gauss_q88(void) {
    int32_t sum = 6;
    for (int i = 0; i < 12; i++) {
        sum += (int32_t)(xorshift32() & 0xFFu) - 128;
    }
    return (int16_t)sum;
}

static uint32_t read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

EXPORT("wasm_get_bin_buf")
uint8_t *wasm_get_bin_buf(void) {
    return g_bin_buf;
}

EXPORT("wasm_init_model")
int32_t wasm_init_model(uint32_t len) {
    if (len < 20 || len > sizeof(g_bin_buf)) return -1;
    const uint8_t *p = g_bin_buf;
    const uint8_t *end = g_bin_buf + len;

    if (p[0] != 'P' || p[1] != 'C' || p[2] != 'A' || p[3] != 'T' ||
        p[4] != '3' || p[5] != '8' || p[6] != '6' || p[7] != 0) {
        return -2;
    }
    p += 8;

    g_bin_len = len;
    g_model.version = read_u32(p); p += 4;
    if (g_model.version == 3) {
        int rc = v3_init_model_ex(g_bin_buf, len, &g_v3, &g_v3_bad);
        if (rc != 0) return rc;
        g_model.ddim_steps   = g_v3.rf_steps;
        g_model.num_layers   = 15;
        g_model.cfg_scale_q8 = g_v3.cfg_scale_q8;
        g_model.flags        = g_v3.flags_v3;
        g_v3_wk.pool  = g_pool;
        g_v3_wk.s1    = buf_s1;
        g_v3_wk.s2    = buf_s2;
        g_v3_wk.s3    = buf_s3;
        g_v3_wk.x     = v3_rf_mem;
        g_v3_wk.v1    = v3_rf_mem + 12288;
        g_v3_wk.v2    = v3_rf_mem + 24576;
        g_v3_wk.v_u   = v3_rf_mem + 36864;
        g_v3_wk.x_tmp = v3_rf_mem + 49152;
        g_v3_wk.w_tmp = v3_rf_mem + 61440;
        return 0;
    }
    if (g_model.version == 4) {
        int rc = v4_init_model(g_bin_buf, len, &g_v4);
        if (rc != 0) return rc;
        g_model.ddim_steps   = g_v4.rf_steps;
        g_model.num_layers   = g_v4.depth;
        g_model.cfg_scale_q8 = g_v4.cfg_scale_q8;
        g_model.flags        = g_v4.flags_v4;
        g_v4_wk.pool  = g_pool;
        g_v4_wk.z     = v3_rf_mem;
        g_v4_wk.v1    = v3_rf_mem + 1024;
        g_v4_wk.v2    = v3_rf_mem + 2048;
        g_v4_wk.v_u   = v3_rf_mem + 3072;
        g_v4_wk.z_tmp = v3_rf_mem + 4096;
        g_v4_wk.w_tmp = v3_rf_mem + 6144;
        return 0;
    }
    if (g_model.version == 5) {
        int rc = v5_init_model(g_bin_buf, len, &g_v5);
        if (rc != 0) return rc;
        g_model.ddim_steps   = 1;
        g_model.num_layers   = g_v5.n_stages;
        g_model.cfg_scale_q8 = g_v5.trunc_psi_q8;
        g_model.flags        = g_v5.flags_v5;
        g_v5_wk.pool  = g_pool;
        g_v5_wk.z     = v3_rf_mem;
        g_v5_wk.w_tmp = v3_rf_mem + 6144;
        return 0;
    }
    if (g_model.version == 6) {
        int rc = v6_init_model(g_bin_buf, len, &g_v6);
        if (rc != 0) return rc;
        g_model.ddim_steps   = g_v6.mask_steps;
        g_model.num_layers   = g_v6.depth;
        g_model.cfg_scale_q8 = g_v6.cfg_scale_q8;
        g_model.flags        = g_v6.flags_v6;
        g_v6_wk.pool  = g_pool;
        g_v6_wk.w_tmp = v3_rf_mem + 6144;
        return 0;
    }
    g_model.ddim_steps = read_u32(p); p += 4;
    g_model.num_layers = read_u32(p); p += 4;

    if ((g_model.version != 1 && g_model.version != 2) ||
        g_model.ddim_steps == 0 || g_model.ddim_steps > MAX_STEPS ||
        (g_model.num_layers != 11 && g_model.num_layers != 15)) {
        return -3;
    }

    if (g_model.version >= 2) {
        if (p + 8 > end) return -4;
        g_model.cfg_scale_q8 = read_u32(p); p += 4;
        g_model.flags        = read_u32(p); p += 4;
    } else {
        g_model.cfg_scale_q8 = 0;
        g_model.flags        = 0;
    }

    size_t sched_bytes = (size_t)g_model.ddim_steps * sizeof(DDIMStep);
    if (p + sched_bytes > end) return -5;
    my_memcpy(g_model.sched, p, sched_bytes);
    p += sched_bytes;

    for (uint32_t i = 0; i < g_model.num_layers; i++) {
        if (p + 16 > end) return -6;
        ConvLayer *l = &g_model.layers[i];
        l->in_c      = read_u32(p); p += 4;
        l->out_c     = read_u32(p); p += 4;
        l->has_time  = read_u32(p); p += 4;
        l->has_relu6 = read_u32(p); p += 4;

        size_t s_bytes = (size_t)l->out_c * 4;
        size_t w_bytes = (size_t)l->out_c * l->in_c * 9;
        size_t b_bytes = (size_t)l->out_c * 4;
        if (p + s_bytes + w_bytes + b_bytes > end) return -7;

        l->scale_q16 = (const int32_t *)p; p += s_bytes;
        l->weights   = (const int8_t *)p;  p += w_bytes;
        l->bias      = (const int32_t *)p; p += b_bytes;

        if (l->has_time) {
            size_t tb_sets = (g_model.cfg_scale_q8 > 256) ? 2u : 1u;
            size_t tb_bytes = (size_t)g_model.ddim_steps * l->out_c * tb_sets * 2;
            if (p + tb_bytes > end) return -8;
            l->time_bias = (const int16_t *)p; p += tb_bytes;
        } else {
            l->time_bias = NULL;
        }
    }

    if (g_model.flags & 2u) {
        for (int i = 0; i < 4; i++) {
            if (p + 8 > end) return -9;
            Conv1x1 *a = &g_model.attn[i];
            a->in_c  = read_u32(p); p += 4;
            a->out_c = read_u32(p); p += 4;
            size_t s_bytes = (size_t)a->out_c * 4;
            size_t w_bytes = (size_t)a->out_c * a->in_c;
            size_t b_bytes = (size_t)a->out_c * 4;
            if (p + s_bytes + w_bytes + b_bytes > end) return -10;
            a->scale_q16 = (const int32_t *)p; p += s_bytes;
            a->weights   = (const int8_t *)p;  p += w_bytes;
            a->bias      = (const int32_t *)p; p += b_bytes;
        }
    }

    if (g_model.flags & 4u) {
        for (int i = 0; i < 5; i++) {
            if (p + 16 > end) return -11;
            ConvLayer *l = &g_model.sr[i];
            l->in_c      = read_u32(p); p += 4;
            l->out_c     = read_u32(p); p += 4;
            l->has_time  = read_u32(p); p += 4;
            l->has_relu6 = read_u32(p); p += 4;
            size_t s_bytes = (size_t)l->out_c * 4;
            size_t w_bytes = (size_t)l->out_c * l->in_c * 9;
            size_t b_bytes = (size_t)l->out_c * 4;
            if (p + s_bytes + w_bytes + b_bytes > end) return -12;
            l->scale_q16 = (const int32_t *)p; p += s_bytes;
            l->weights   = (const int8_t *)p;  p += w_bytes;
            l->bias      = (const int32_t *)p; p += b_bytes;
            l->time_bias = NULL;
        }
    }

    if (g_model.flags & 16u) {
        for (int i = 0; i < 4; i++) {
            if (p + 8 > end) return -13;
            Conv1x1 *a = &g_model.attn8[i];
            a->in_c  = read_u32(p); p += 4;
            a->out_c = read_u32(p); p += 4;
            size_t s_bytes = (size_t)a->out_c * 4;
            size_t w_bytes = (size_t)a->out_c * a->in_c;
            size_t b_bytes = (size_t)a->out_c * 4;
            if (p + s_bytes + w_bytes + b_bytes > end) return -14;
            a->scale_q16 = (const int32_t *)p; p += s_bytes;
            a->weights   = (const int8_t *)p;  p += w_bytes;
            a->bias      = (const int32_t *)p; p += b_bytes;
        }
    }

    if (g_model.flags & 32u) {
        if (p + 4 > end) return -15;
        g_model.sr_ddim_steps = read_u32(p); p += 4;
        if (g_model.sr_ddim_steps == 0 || g_model.sr_ddim_steps > MAX_STEPS) return -16;
        size_t s_sched = (size_t)g_model.sr_ddim_steps * sizeof(DDIMStep);
        if (p + s_sched > end) return -17;
        my_memcpy(g_model.sr_sched, p, s_sched); p += s_sched;
        for (int i = 0; i < 5; i++) {
            if (p + 16 > end) return -18;
            ConvLayer *l = &g_model.sr_diff[i];
            l->in_c      = read_u32(p); p += 4;
            l->out_c     = read_u32(p); p += 4;
            l->has_time  = read_u32(p); p += 4;
            l->has_relu6 = read_u32(p); p += 4;
            size_t s_bytes = (size_t)l->out_c * 4;
            size_t w_bytes = (size_t)l->out_c * l->in_c * 9;
            size_t b_bytes = (size_t)l->out_c * 4;
            if (p + s_bytes + w_bytes + b_bytes > end) return -19;
            l->scale_q16 = (const int32_t *)p; p += s_bytes;
            l->weights   = (const int8_t *)p;  p += w_bytes;
            l->bias      = (const int32_t *)p; p += b_bytes;
            if (l->has_time) {
                size_t tb_bytes = (size_t)g_model.sr_ddim_steps * l->out_c * 2;
                if (p + tb_bytes > end) return -20;
                l->time_bias = (const int16_t *)p; p += tb_bytes;
            } else { l->time_bias = NULL; }
        }
    }

    if (g_model.flags & 64u) {
        for (int i = 0; i < 9; i++) {
            if (p + 16 > end) return -21;
            ConvLayer *l = &g_model.esr[i];
            l->in_c      = read_u32(p); p += 4;
            l->out_c     = read_u32(p); p += 4;
            l->has_time  = read_u32(p); p += 4;
            l->has_relu6 = read_u32(p); p += 4;
            size_t s_bytes = (size_t)l->out_c * 4;
            size_t w_bytes = (size_t)l->out_c * l->in_c * 9;
            size_t b_bytes = (size_t)l->out_c * 4;
            if (p + s_bytes + w_bytes + b_bytes > end) return -22;
            l->scale_q16 = (const int32_t *)p; p += s_bytes;
            l->weights   = (const int8_t *)p;  p += w_bytes;
            l->bias      = (const int32_t *)p; p += b_bytes;
            l->time_bias = NULL;
        }
    }

    return 0;
}

EXPORT("wasm_get_ddim_steps")  uint32_t wasm_get_ddim_steps(void)  { return g_model.ddim_steps; }
EXPORT("wasm_get_flags")       uint32_t wasm_get_flags(void)       { return g_model.flags; }
EXPORT("wasm_get_num_layers")  uint32_t wasm_get_num_layers(void)  { return g_model.num_layers; }
EXPORT("wasm_get_cfg_q8")      uint32_t wasm_get_cfg_q8(void)      { return g_model.cfg_scale_q8; }
EXPORT("wasm_get_step_size")   uint32_t wasm_get_step_size(void)   { return 32u; }
EXPORT("wasm_get_num_classes") uint32_t wasm_get_num_classes(void) {
    if (g_model.version == 3) return g_v3.num_classes;
    if (g_model.version == 4) return g_v4.num_classes;
    if (g_model.version == 5) return g_v5.num_classes;
    if (g_model.version == 6) return g_v6.num_classes;
    return 3u;
}
EXPORT("wasm_get_out_size")    uint32_t wasm_get_out_size(void) {
    if (g_model.version == 3) {
        if (g_v3.flags_v3 & (1u | 4u)) return 128u;
        return (g_v3.in_ch == 12) ? 64u : 32u;
    }
    if (g_model.version == 4) {
        return (g_v4.flags_v4 & 1u) ? 128u : 64u;
    }
    if (g_model.version == 5) {
        return g_v5.out_res;
    }
    if (g_model.version == 6) {
        return g_v6.out_res;
    }
    return (g_model.flags & (4u | 32u | 64u)) ? 64u : 32u;
}

/* Fast unrolled 3x3 INT8 convolution (interior pixels have zero bounds checks) */
static void conv3x3_int8(
    const int16_t *in,
    int16_t *out,
    int H, int W,
    const ConvLayer *l,
    int step_idx,
    int tb_offset,
    int add_res,
    int relu6_max
) {
    int in_c = (int)l->in_c;
    int out_c = (int)l->out_c;
    int hw = H * W;

    for (int oc = 0; oc < out_c; oc++) {
        int32_t scale = l->scale_q16[oc];
        int32_t bias = l->bias[oc];
        if (l->has_time) {
            bias += (int32_t)l->time_bias[(tb_offset + step_idx) * out_c + oc];
        }
        const int8_t *w_oc = l->weights + (size_t)oc * in_c * 9;
        int16_t *out_oc = out + oc * hw;
        const int16_t *res_oc = add_res ? (in + oc * hw) : NULL;

        for (int y = 0; y < H; y++) {
            int interior_y = (y > 0 && y < H - 1);
            for (int x = 0; x < W; x++) {
                int32_t acc = 0;
                if (interior_y && x > 0 && x < W - 1) {
                    int c_off = y * W + x;
                    for (int ic = 0; ic < in_c; ic++) {
                        const int16_t *p = in + ic * hw + c_off;
                        const int8_t *w = w_oc + ic * 9;
                        acc += (int32_t)p[-W - 1] * w[0] + (int32_t)p[-W] * w[1] + (int32_t)p[-W + 1] * w[2]
                             + (int32_t)p[-1]     * w[3] + (int32_t)p[0]  * w[4] + (int32_t)p[1]      * w[5]
                             + (int32_t)p[W - 1]  * w[6] + (int32_t)p[W]  * w[7] + (int32_t)p[W + 1]  * w[8];
                    }
                } else {
                    for (int ic = 0; ic < in_c; ic++) {
                        const int16_t *in_ic = in + ic * hw;
                        const int8_t *w_k = w_oc + ic * 9;
                        for (int ky = -1; ky <= 1; ky++) {
                            int iy = y + ky;
                            if ((unsigned)iy < (unsigned)H) {
                                int row_off = iy * W;
                                const int8_t *w_row = w_k + (ky + 1) * 3;
                                for (int kx = -1; kx <= 1; kx++) {
                                    int ix = x + kx;
                                    if ((unsigned)ix < (unsigned)W) {
                                        acc += (int32_t)in_ic[row_off + ix] * (int32_t)w_row[kx + 1];
                                    }
                                }
                            }
                        }
                    }
                }
                int32_t val = (int32_t)(((int64_t)acc * (int64_t)scale) >> 16) + bias;
                if (res_oc) {
                    if (add_res == 2) val = (val >> 2) + (int32_t)res_oc[y * W + x];
                    else val += (int32_t)res_oc[y * W + x];
                }
                if (l->has_relu6) {
                    if (val < 0) val = 0;
                    else if (val > relu6_max) val = relu6_max;
                } else {
                    if (val < -32768) val = -32768;
                    else if (val > 32767) val = 32767;
                }
                out_oc[y * W + x] = (int16_t)val;
            }
        }
    }
}

static void avgpool2x2(const int16_t *in, int16_t *out, int C, int H, int W) {
    int H2 = H >> 1, W2 = W >> 1;
    int hw = H * W, hw2 = H2 * W2;
    for (int c = 0; c < C; c++) {
        const int16_t *src = in + c * hw;
        int16_t *dst = out + c * hw2;
        for (int y = 0; y < H2; y++) {
            int sy = y << 1;
            for (int x = 0; x < W2; x++) {
                int sx = x << 1;
                int32_t s = (int32_t)src[sy * W + sx]
                          + (int32_t)src[sy * W + sx + 1]
                          + (int32_t)src[(sy + 1) * W + sx]
                          + (int32_t)src[(sy + 1) * W + sx + 1];
                dst[y * W2 + x] = (int16_t)(s >> 2);
            }
        }
    }
}

static void upsample2x_nearest(const int16_t *in, int16_t *out, int C, int H, int W) {
    int H2 = H << 1, W2 = W << 1;
    int hw = H * W, hw2 = H2 * W2;
    for (int c = 0; c < C; c++) {
        const int16_t *src = in + c * hw;
        int16_t *dst = out + c * hw2;
        for (int y = 0; y < H; y++) {
            int dy = y << 1;
            for (int x = 0; x < W; x++) {
                int16_t v = src[y * W + x];
                int dx = x << 1;
                dst[dy * W2 + dx] = v;
                dst[dy * W2 + dx + 1] = v;
                dst[(dy + 1) * W2 + dx] = v;
                dst[(dy + 1) * W2 + dx + 1] = v;
            }
        }
    }
}

static const uint16_t EXP_LUT[256] = {
    256, 248, 240, 233, 226, 219, 212, 206, 199, 193, 187, 182, 176, 171, 165, 160,
    155, 150, 146, 141, 137, 133, 129, 125, 121, 117, 114, 110, 107, 103, 100,  97,
     94,  91,  88,  86,  83,  81,  78,  76,  73,  71,  69,  67,  65,  63,  61,  59,
     57,  55,  54,  52,  50,  49,  47,  46,  44,  43,  42,  41,  39,  38,  37,  36,
     35,  34,  33,  32,  31,  30,  29,  28,  27,  26,  25,  25,  24,  23,  22,  22,
     21,  20,  20,  19,  19,  18,  17,  17,  16,  16,  15,  15,  14,  14,  14,  13,
     13,  12,  12,  12,  11,  11,  11,  10,  10,  10,   9,   9,   9,   8,   8,   8,
      8,   7,   7,   7,   7,   7,   6,   6,   6,   6,   6,   5,   5,   5,   5,   5,
      5,   5,   4,   4,   4,   4,   4,   4,   4,   4,   3,   3,   3,   3,   3,   3,
      3,   3,   3,   3,   3,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,
      2,   2,   2,   2,   2,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0
};

static void conv1x1_int8(const int16_t *in, int16_t *out, int N, const Conv1x1 *l) {
    int in_c = (int)l->in_c, out_c = (int)l->out_c;
    for (int oc = 0; oc < out_c; oc++) {
        int32_t scale = l->scale_q16[oc];
        int32_t bias = l->bias[oc];
        const int8_t *w_oc = l->weights + (size_t)oc * in_c;
        int16_t *out_oc = out + oc * N;
        for (int i = 0; i < N; i++) {
            int32_t acc = 0;
            for (int ic = 0; ic < in_c; ic++) {
                acc += (int32_t)in[ic * N + i] * (int32_t)w_oc[ic];
            }
            int32_t val = (int32_t)(((int64_t)acc * (int64_t)scale) >> 16) + bias;
            if (val < -32768) val = -32768;
            else if (val > 32767) val = 32767;
            out_oc[i] = (int16_t)val;
        }
    }
}

static void self_attn_int8(const Model *m, int16_t *x, int16_t *tmp_out, int C, int N, const Conv1x1 *attn) {
    static int16_t q_buf[128 * 64];
    static int16_t k_buf[128 * 64];
    static int16_t v_buf[128 * 64];
    static int16_t ctx_buf[128 * 64];
    int c_attn = (int)attn[0].out_c;
    int q11 = (m->flags & 8u) ? 1 : 0;
    int score_shift = q11 ? 14 : 11;
    int diff_shift  = q11 ? 6  : 3;
    int relu6_max   = q11 ? (6 * 2048) : RELU6_MAX;

    conv1x1_int8(x, q_buf, N, &attn[0]);
    conv1x1_int8(x, k_buf, N, &attn[1]);
    conv1x1_int8(x, v_buf, N, &attn[2]);

    for (int i = 0; i < N; i++) {
        int32_t scores[64], w[64];
        int32_t max_s = -2147483647, sum_w = 0;
        for (int j = 0; j < N; j++) {
            int64_t dot = 0;
            for (int d = 0; d < c_attn; d++) {
                dot += (int64_t)q_buf[d * N + i] * (int64_t)k_buf[d * N + j];
            }
            scores[j] = (int32_t)(dot >> score_shift);
            if (scores[j] > max_s) max_s = scores[j];
        }
        for (int j = 0; j < N; j++) {
            int32_t diff = (max_s - scores[j]) >> diff_shift;
            w[j] = (diff >= 256) ? 0 : (int32_t)EXP_LUT[diff];
            sum_w += w[j];
        }
        if (sum_w <= 0) sum_w = 1;
        for (int d = 0; d < c_attn; d++) {
            int32_t acc = 0;
            for (int j = 0; j < N; j++) acc += w[j] * (int32_t)v_buf[d * N + j];
            int32_t val = (acc >= 0) ? ((acc + (sum_w >> 1)) / sum_w) : ((acc - (sum_w >> 1)) / sum_w);
            if (val < -32768) val = -32768;
            else if (val > 32767) val = 32767;
            ctx_buf[d * N + i] = (int16_t)val;
        }
    }

    conv1x1_int8(ctx_buf, tmp_out, N, &attn[3]);
    for (int c = 0; c < C * N; c++) {
        int32_t val = (int32_t)x[c] + (int32_t)tmp_out[c];
        if (val < 0) val = 0;
        else if (val > relu6_max) val = relu6_max;
        x[c] = (int16_t)val;
    }
}

static void unet_forward(const Model *m, const int16_t *x_in, int16_t *eps_out, int step, int tb_offset) {
    int res = (int)(m->flags & 1u);
    int r6  = (m->flags & 8u) ? (6 * 2048) : RELU6_MAX;
    if (m->num_layers == 11) {
        /* 3-level v1 U-Net (32 -> 16 -> 8) */
        int c1 = (int)m->layers[1].out_c;
        int c2 = (int)m->layers[3].out_c;
        int c3 = (int)m->layers[5].out_c;
        conv3x3_int8(x_in,  buf_b,  32, 32, &m->layers[0], step, tb_offset, 0, r6);
        conv3x3_int8(buf_b, buf_s1, 32, 32, &m->layers[1], step, tb_offset, res, r6);
        avgpool2x2(buf_s1, buf_a, c1, 32, 32);

        conv3x3_int8(buf_a, buf_b,  16, 16, &m->layers[2], step, tb_offset, 0, r6);
        conv3x3_int8(buf_b, buf_s2, 16, 16, &m->layers[3], step, tb_offset, res, r6);
        avgpool2x2(buf_s2, buf_a, c2, 16, 16);

        conv3x3_int8(buf_a, buf_b, 8, 8, &m->layers[4], step, tb_offset, 0, r6);
        conv3x3_int8(buf_b, buf_a, 8, 8, &m->layers[5], step, tb_offset, res, r6);

        upsample2x_nearest(buf_a, buf_b, c3, 8, 8);
        my_memcpy(buf_b + c3 * 16 * 16, buf_s2, (size_t)c2 * 16 * 16 * sizeof(int16_t));
        conv3x3_int8(buf_b, buf_a, 16, 16, &m->layers[6], step, tb_offset, 0, r6);
        conv3x3_int8(buf_a, buf_b, 16, 16, &m->layers[7], step, tb_offset, res, r6);

        upsample2x_nearest(buf_b, buf_a, c2, 16, 16);
        my_memcpy(buf_a + c2 * 32 * 32, buf_s1, (size_t)c1 * 32 * 32 * sizeof(int16_t));
        conv3x3_int8(buf_a, buf_b, 32, 32, &m->layers[8], step, tb_offset, 0, r6);
        conv3x3_int8(buf_b, buf_a, 32, 32, &m->layers[9], step, tb_offset, res, r6);

        conv3x3_int8(buf_a, eps_out, 32, 32, &m->layers[10], step, tb_offset, 0, r6);
        return;
    }

    /* 4-level U-Net (32 -> 16 -> 8 -> 4) */
    int c1 = (int)m->layers[1].out_c;
    int c2 = (int)m->layers[3].out_c;
    int c3 = (int)m->layers[5].out_c;
    int c4 = (int)m->layers[7].out_c;

    conv3x3_int8(x_in,  buf_b,  32, 32, &m->layers[0], step, tb_offset, 0, r6);
    conv3x3_int8(buf_b, buf_s1, 32, 32, &m->layers[1], step, tb_offset, res, r6);
    avgpool2x2(buf_s1, buf_a, c1, 32, 32);

    conv3x3_int8(buf_a, buf_b,  16, 16, &m->layers[2], step, tb_offset, 0, r6);
    conv3x3_int8(buf_b, buf_s2, 16, 16, &m->layers[3], step, tb_offset, res, r6);
    avgpool2x2(buf_s2, buf_a, c2, 16, 16);

    conv3x3_int8(buf_a, buf_b,  8, 8, &m->layers[4], step, tb_offset, 0, r6);
    conv3x3_int8(buf_b, buf_s3, 8, 8, &m->layers[5], step, tb_offset, res, r6);
    avgpool2x2(buf_s3, buf_a, c3, 8, 8);

    conv3x3_int8(buf_a, buf_b, 4, 4, &m->layers[6], step, tb_offset, 0, r6);
    conv3x3_int8(buf_b, buf_a, 4, 4, &m->layers[7], step, tb_offset, res, r6);
    if (m->flags & 2u) {
        self_attn_int8(m, buf_a, buf_b, c4, 16, m->attn);
    }

    upsample2x_nearest(buf_a, buf_b, c4, 4, 4);
    my_memcpy(buf_b + c4 * 8 * 8, buf_s3, (size_t)c3 * 8 * 8 * sizeof(int16_t));
    conv3x3_int8(buf_b, buf_a, 8, 8, &m->layers[8], step, tb_offset, 0, r6);
    conv3x3_int8(buf_a, buf_b, 8, 8, &m->layers[9], step, tb_offset, res, r6);
    if (m->flags & 16u) {
        self_attn_int8(m, buf_b, buf_a, c3, 64, m->attn8);
    }

    upsample2x_nearest(buf_b, buf_a, c3, 8, 8);
    my_memcpy(buf_a + c3 * 16 * 16, buf_s2, (size_t)c2 * 16 * 16 * sizeof(int16_t));
    conv3x3_int8(buf_a, buf_b, 16, 16, &m->layers[10], step, tb_offset, 0, r6);
    conv3x3_int8(buf_b, buf_a, 16, 16, &m->layers[11], step, tb_offset, res, r6);

    upsample2x_nearest(buf_a, buf_b, c2, 16, 16);
    my_memcpy(buf_b + c2 * 32 * 32, buf_s1, (size_t)c1 * 32 * 32 * sizeof(int16_t));
    conv3x3_int8(buf_b, buf_a, 32, 32, &m->layers[12], step, tb_offset, 0, r6);
    conv3x3_int8(buf_a, buf_b, 32, 32, &m->layers[13], step, tb_offset, res, r6);

    conv3x3_int8(buf_b, eps_out, 32, 32, &m->layers[14], step, tb_offset, 0, r6);
}

EXPORT("wasm_start_class")
int16_t *wasm_start_class(uint32_t seed, int32_t cls_id) {
    rng_state = seed ? seed : 1u;
    g_cls_id = cls_id;
    if (g_model.version == 3) {
        if (g_cls_id < 0 || (uint32_t)g_cls_id >= g_v3.num_classes) g_cls_id = 1;
        int n = (int)g_v3.in_ch * 32 * 32;
        for (int i = 0; i < n; i++) g_v3_wk.x[i] = (int16_t)(rand_gauss_q88() << 3);
        if (g_v3.in_ch == 12) {
            for (int c = 0; c < 3; c++)
                for (int i = 0; i < 1024; i++)
                    buf_x0[c * 1024 + i] = (int16_t)(((int32_t)g_v3_wk.x[(c * 4 + 0) * 1024 + i]
                                                    + (int32_t)g_v3_wk.x[(c * 4 + 1) * 1024 + i]
                                                    + (int32_t)g_v3_wk.x[(c * 4 + 2) * 1024 + i]
                                                    + (int32_t)g_v3_wk.x[(c * 4 + 3) * 1024 + i]) >> 5);
        } else {
            for (int i = 0; i < 3072; i++) buf_x0[i] = g_v3_wk.x[i] >> 3;
        }
        return buf_x0;
    }
    if (g_model.version == 4) {
        if (g_cls_id < 0 || (uint32_t)g_cls_id >= g_v4.num_classes) g_cls_id = 1;
        for (int i = 0; i < 4 * 16 * 16; i++) g_v4_wk.z[i] = (int16_t)(rand_gauss_q88() << 3);
        for (int c = 0; c < 3; c++) {
            for (int y = 0; y < 32; y++) {
                for (int x = 0; x < 32; x++) {
                    buf_x0[c * 1024 + y * 32 + x] = g_v4_wk.z[c * 256 + (y >> 1) * 16 + (x >> 1)] >> 4;
                }
            }
        }
        return buf_x0;
    }
    if (g_model.version == 5) {
        if (g_cls_id < 0 || (uint32_t)g_cls_id >= g_v5.num_classes) g_cls_id = 1;
        for (uint32_t i = 0; i < g_v5.z_dim; i++) g_v5_wk.z[i] = (int16_t)(rand_gauss_q88() << 3);
        for (int i = 0; i < 3 * 32 * 32; i++) buf_x0[i] = g_v5_wk.z[i % (int)g_v5.z_dim] >> 3;
        return buf_x0;
    }
    if (g_model.version == 6) {
        if (g_cls_id < 0 || (uint32_t)g_cls_id >= g_v6.num_classes) g_cls_id = 1;
        v6_reset_tokens(&g_v6, &g_v6_wk);
        for (int i = 0; i < 3 * 32 * 32; i++) buf_x0[i] = 0;
        return buf_x0;
    }
    int q11 = (g_model.flags & 8u) ? 1 : 0;
    for (int i = 0; i < 3 * 32 * 32; i++) {
        int16_t g = rand_gauss_q88();
        buf_x[i] = q11 ? (int16_t)(g << 3) : g;
        buf_x0[i] = g;
    }
    return buf_x0;
}

EXPORT("wasm_start")
int16_t *wasm_start(uint32_t seed) {
    return wasm_start_class(seed, 1);
}

EXPORT("wasm_step")
int16_t *wasm_step(uint32_t s) {
    if (g_model.version == 3) {
        v3_rf_step(&g_v3, &g_v3_wk, s, g_cls_id);
        if (g_v3.in_ch == 12) {
            /* Return 32x32 Q8.8 preview for progressive CRT without changing persian_worker.js */
            for (int c = 0; c < 3; c++)
                for (int i = 0; i < 1024; i++)
                    buf_x0[c * 1024 + i] = (int16_t)(((int32_t)g_v3_wk.x_tmp[(c * 4 + 0) * 1024 + i]
                                                    + (int32_t)g_v3_wk.x_tmp[(c * 4 + 1) * 1024 + i]
                                                    + (int32_t)g_v3_wk.x_tmp[(c * 4 + 2) * 1024 + i]
                                                    + (int32_t)g_v3_wk.x_tmp[(c * 4 + 3) * 1024 + i]) >> 5);
        } else {
            for (int i = 0; i < 3072; i++) buf_x0[i] = g_v3_wk.x_tmp[i] >> 3;
        }
        return buf_x0;
    }
    if (g_model.version == 4) {
        v4_rf_step(&g_v4, &g_v4_wk, s, g_cls_id);
        /* Fast 64x64 VAE preview -> 2x2 box-averaged 32x32 Q8.8 for authentic live CRT filmstrip */
        int16_t *rgb64 = g_pool + 262144;
        v4_vae_decode(&g_v4, &g_v4_wk, g_v4_wk.z_tmp, rgb64, 0);
        for (int c = 0; c < 3; c++) {
            const int16_t *src = rgb64 + c * 4096;
            int16_t *dst = buf_x0 + c * 1024;
            for (int y = 0; y < 32; y++) {
                int sy = y << 1;
                for (int x = 0; x < 32; x++) {
                    int sx = x << 1;
                    int32_t v = (int32_t)src[sy * 64 + sx] + (int32_t)src[sy * 64 + sx + 1]
                              + (int32_t)src[(sy + 1) * 64 + sx] + (int32_t)src[(sy + 1) * 64 + sx + 1];
                    dst[y * 32 + x] = (int16_t)(v >> 5); /* /4 and >>3 (Q4.11 -> Q8.8) */
                }
            }
        }
        return buf_x0;
    }
    if (g_model.version == 5) {
        int sz = v5_generate(&g_v5, &g_v5_wk, g_v5_wk.z, g_cls_id, buf_s1);
        int stride = sz / 32;
        for (int c = 0; c < 3; c++) {
            const int16_t *src = buf_s1 + c * sz * sz;
            int16_t *dst = buf_x0 + c * 1024;
            for (int y = 0; y < 32; y++) {
                for (int x = 0; x < 32; x++) {
                    dst[y * 32 + x] = src[(y * stride) * sz + (x * stride)] >> 3;
                }
            }
        }
        return buf_x0;
    }
    if (g_model.version == 6) {
        v6_maskgit_step(&g_v6, &g_v6_wk, s, g_cls_id, xorshift32);
        int sz = v6_vqgan_decode(&g_v6, &g_v6_wk, g_v6_wk.preview, buf_s1);
        int stride = sz / 32;
        for (int c = 0; c < 3; c++) {
            const int16_t *src = buf_s1 + c * sz * sz;
            int16_t *dst = buf_x0 + c * 1024;
            for (int y = 0; y < 32; y++) {
                for (int x = 0; x < 32; x++) {
                    dst[y * 32 + x] = src[(y * stride) * sz + (x * stride)] >> 3;
                }
            }
        }
        return buf_x0;
    }
    int q11 = (g_model.flags & 8u) ? 1 : 0;
    int q_one = q11 ? 2048 : Q8_ONE;
    if (g_model.cfg_scale_q8 > 256) {
        unet_forward(&g_model, buf_x, buf_eps_u, (int)s, (int)g_model.ddim_steps);
        unet_forward(&g_model, buf_x, buf_eps,   (int)s, 0);
        for (int i = 0; i < 3 * 32 * 32; i++) {
            int32_t eu = (int32_t)buf_eps_u[i];
            int32_t ec = (int32_t)buf_eps[i];
            int32_t v = eu + (((int32_t)g_model.cfg_scale_q8 * (ec - eu)) >> 8);
            if (v < -32768) v = -32768;
            else if (v > 32767) v = 32767;
            buf_eps[i] = (int16_t)v;
        }
    } else {
        unet_forward(&g_model, buf_x, buf_eps, (int)s, 0);
    }

    const DDIMStep *st = &g_model.sched[s];
    int is_last = (s == g_model.ddim_steps - 1);
    for (int i = 0; i < 3 * 32 * 32; i++) {
        int32_t xv = (int32_t)buf_x[i];
        int32_t ev = (int32_t)buf_eps[i];
        int32_t num = xv - (int32_t)(((int64_t)st->sqrt_om_a_t * ev) >> 16);
        int32_t x0  = (int32_t)(((int64_t)num * st->inv_sqrt_a_t) >> 16);
        if (x0 < -q_one) x0 = -q_one;
        else if (x0 > q_one) x0 = q_one;
        buf_x0[i] = (int16_t)(q11 ? (x0 >> 3) : x0);
        if (is_last) {
            buf_x[i] = (int16_t)x0;
        } else {
            int32_t xn = (int32_t)(((int64_t)st->sqrt_a_next * x0
                                  + (int64_t)st->sqrt_om_a_next * ev) >> 16);
            if (xn < -32768) xn = -32768;
            else if (xn > 32767) xn = 32767;
            buf_x[i] = (int16_t)xn;
        }
    }
    return buf_x0;
}

static void upsample2x_bilinear(const int16_t *in, int16_t *out, int C, int H, int W) {
    int H2 = H << 1, W2 = W << 1;
    int hw = H * W, hw2 = H2 * W2;
    for (int c = 0; c < C; c++) {
        const int16_t *src = in + c * hw;
        int16_t *dst = out + c * hw2;
        for (int oy = 0; oy < H2; oy++) {
            int y0 = oy >> 1;
            int y1 = (oy & 1) ? (y0 + 1) : (y0 - 1);
            if (y1 < 0) y1 = 0; else if (y1 >= H) y1 = H - 1;
            const int16_t *r0 = src + y0 * W, *r1 = src + y1 * W;
            int16_t *drow = dst + oy * W2;
            for (int ox = 0; ox < W2; ox++) {
                int x0 = ox >> 1;
                int x1 = (ox & 1) ? (x0 + 1) : (x0 - 1);
                if (x1 < 0) x1 = 0; else if (x1 >= W) x1 = W - 1;
                int32_t v = 9 * (int32_t)r0[x0] + 3 * (int32_t)r0[x1]
                          + 3 * (int32_t)r1[x0] +     (int32_t)r1[x1] + 8;
                drow[ox] = (int16_t)(v >> 4);
            }
        }
    }
}

static void pixel_shuffle_2x(const int16_t *in, int16_t *out, int out_c, int H, int W) {
    int H2 = H << 1, W2 = W << 1;
    int hw = H * W, hw2 = H2 * W2;
    for (int oc = 0; oc < out_c; oc++) {
        int16_t *dst = out + oc * hw2;
        for (int dy = 0; dy < 2; dy++) {
            for (int dx = 0; dx < 2; dx++) {
                const int16_t *src = in + (oc * 4 + dy * 2 + dx) * hw;
                for (int y = 0; y < H; y++) {
                    int16_t *drow = dst + (y * 2 + dy) * W2 + dx;
                    const int16_t *srow = src + y * W;
                    for (int x = 0; x < W; x++) drow[x * 2] = srow[x];
                }
            }
        }
    }
}

EXPORT("wasm_finish_sr")
int16_t *wasm_finish_sr(void) {
    if (g_model.version == 3) {
        if (g_v3.flags_v3 & 4u) {
            Stage2ESR s2;
            v3_pixel_shuffle_2x(g_v3_wk.x, buf_sr_in, 3, 32, 32);
            for (int i = 0; i < 3 * 64 * 64; i++) {
                if (buf_sr_in[i] < -V3_Q11_ONE) buf_sr_in[i] = -V3_Q11_ONE;
                else if (buf_sr_in[i] > V3_Q11_ONE) buf_sr_in[i] = V3_Q11_ONE;
            }
            if (g_v3.stage1_bytes + g_v3.stage2_bytes <= g_bin_len &&
                v3_init_stage2(g_bin_buf + g_v3.stage1_bytes, g_v3.stage2_bytes, &s2) == 0 &&
                s2.c_sr <= 64) {
                /* g_pool: 512KB esr_a + 512KB esr_b (up to c_sr=64); buf_s1: 128KB out128 (96KB) */
                v3_run_stage2(&s2, g_v3_wk.w_tmp, buf_sr_in, g_pool, g_pool + 262144, buf_s1);
                for (int i = 0; i < 3 * 128 * 128; i++) buf_s1[i] = buf_s1[i] >> 3;
                return buf_s1;
            }
        }
        int16_t *out_rgb = g_pool + 262144; /* 128 KB safe non-overlapping output buffer */
        int sz = v3_decode_output(&g_v3, &g_v3_wk, g_v3_wk.x, out_rgb);
        int n = 3 * sz * sz;
        for (int i = 0; i < n; i++) out_rgb[i] = out_rgb[i] >> 3; /* Q4.11 -> Q8.8 for JS */
        return out_rgb;
    }
    if (g_model.version == 4) {
        int16_t *out_rgb = g_pool + 262144;
        int sz = v4_vae_decode(&g_v4, &g_v4_wk, g_v4_wk.z, out_rgb, 1);
        int n = 3 * sz * sz;
        for (int i = 0; i < n; i++) out_rgb[i] = out_rgb[i] >> 3; /* Q4.11 -> Q8.8 for JS */
        return out_rgb;
    }
    if (g_model.version == 5) {
        int n = 3 * (int)g_v5.out_res * (int)g_v5.out_res;
        for (int i = 0; i < n; i++) buf_s1[i] = buf_s1[i] >> 3; /* Q4.11 -> Q8.8 */
        return buf_s1;
    }
    if (g_model.version == 6) {
        int sz = v6_vqgan_decode(&g_v6, &g_v6_wk, g_v6_wk.tokens, buf_s1);
        int n = 3 * sz * sz;
        for (int i = 0; i < n; i++) buf_s1[i] = buf_s1[i] >> 3; /* Q4.11 -> Q8.8 */
        return buf_s1;
    }
    int q11 = (g_model.flags & 8u) ? 1 : 0;
    int q_one = q11 ? 2048 : Q8_ONE;
    int r6 = q11 ? (6 * 2048) : RELU6_MAX;
    if (g_model.flags & 64u) {
        upsample2x_bilinear(buf_x, buf_sr_in, 3, 32, 32);
        conv3x3_int8(buf_x, buf_a, 32, 32, &g_model.esr[0], 0, 0, 0, r6);
        conv3x3_int8(buf_a, buf_b, 32, 32, &g_model.esr[1], 0, 0, 2, r6);
        conv3x3_int8(buf_b, buf_a, 32, 32, &g_model.esr[2], 0, 0, 2, r6);
        conv3x3_int8(buf_a, buf_b, 32, 32, &g_model.esr[3], 0, 0, 2, r6);
        conv3x3_int8(buf_b, buf_a, 32, 32, &g_model.esr[4], 0, 0, 2, r6);
        conv3x3_int8(buf_a, buf_b, 32, 32, &g_model.esr[5], 0, 0, 2, r6);
        conv3x3_int8(buf_b, buf_a, 32, 32, &g_model.esr[6], 0, 0, 0, r6);
        pixel_shuffle_2x(buf_a, buf_b, 32, 32, 32);
        conv3x3_int8(buf_b, buf_a, 64, 64, &g_model.esr[7], 0, 0, 0, r6);
        conv3x3_int8(buf_a, buf_b, 64, 64, &g_model.esr[8], 0, 0, 0, r6);
        for (int i = 0; i < 3 * 64 * 64; i++) {
            int32_t v = (int32_t)buf_sr_in[i] + (int32_t)buf_b[i];
            if (v < -q_one) v = -q_one;
            else if (v > q_one) v = q_one;
            buf_sr_in[i] = (int16_t)(q11 ? (v >> 3) : v);
        }
        return buf_sr_in;
    }
    if (g_model.flags & 32u) {
        upsample2x_nearest(buf_x, buf_sr_x + 3 * 64 * 64, 3, 32, 32);
        for (int i = 0; i < 3 * 64 * 64; i++) {
            int16_t g = rand_gauss_q88();
            buf_sr_x[i] = q11 ? (int16_t)(g << 3) : g;
        }
        for (uint32_t s = 0; s < g_model.sr_ddim_steps; s++) {
            conv3x3_int8(buf_sr_x, buf_a, 64, 64, &g_model.sr_diff[0], (int)s, 0, 0, r6);
            conv3x3_int8(buf_a,    buf_b, 64, 64, &g_model.sr_diff[1], (int)s, 0, 1, r6);
            conv3x3_int8(buf_b,    buf_a, 64, 64, &g_model.sr_diff[2], (int)s, 0, 1, r6);
            conv3x3_int8(buf_a,    buf_b, 64, 64, &g_model.sr_diff[3], (int)s, 0, 1, r6);
            conv3x3_int8(buf_b,    buf_a, 64, 64, &g_model.sr_diff[4], (int)s, 0, 0, r6);
            const DDIMStep *st = &g_model.sr_sched[s];
            int is_last = (s == g_model.sr_ddim_steps - 1);
            for (int i = 0; i < 3 * 64 * 64; i++) {
                int32_t xv = (int32_t)buf_sr_x[i], ev = (int32_t)buf_a[i];
                int32_t num = xv - (int32_t)(((int64_t)st->sqrt_om_a_t * ev) >> 16);
                int32_t x0  = (int32_t)(((int64_t)num * st->inv_sqrt_a_t) >> 16);
                if (x0 < -q_one) x0 = -q_one; else if (x0 > q_one) x0 = q_one;
                if (is_last) buf_sr_x[i] = (int16_t)x0;
                else {
                    int32_t xn = (int32_t)(((int64_t)st->sqrt_a_next * x0 + (int64_t)st->sqrt_om_a_next * ev) >> 16);
                    if (xn < -32768) xn = -32768; else if (xn > 32767) xn = 32767;
                    buf_sr_x[i] = (int16_t)xn;
                }
            }
        }
        for (int i = 0; i < 3 * 64 * 64; i++) buf_sr_in[i] = q11 ? (buf_sr_x[i] >> 3) : buf_sr_x[i];
        return buf_sr_in;
    }
    if (!(g_model.flags & 4u)) {
        if (q11) { for (int i = 0; i < 3 * 32 * 32; i++) buf_x0[i] = buf_x[i] >> 3; return buf_x0; }
        return buf_x;
    }
    upsample2x_nearest(buf_x, buf_sr_in, 3, 32, 32);
    conv3x3_int8(buf_sr_in, buf_a, 64, 64, &g_model.sr[0], 0, 0, 0, r6);
    conv3x3_int8(buf_a,     buf_b, 64, 64, &g_model.sr[1], 0, 0, 1, r6);
    conv3x3_int8(buf_b,     buf_a, 64, 64, &g_model.sr[2], 0, 0, 1, r6);
    conv3x3_int8(buf_a,     buf_b, 64, 64, &g_model.sr[3], 0, 0, 1, r6);
    conv3x3_int8(buf_b,     buf_a, 64, 64, &g_model.sr[4], 0, 0, 0, r6);
    for (int i = 0; i < 3 * 64 * 64; i++) {
        int32_t v = (int32_t)buf_sr_in[i] + (int32_t)buf_a[i];
        if (v < -q_one) v = -q_one;
        else if (v > q_one) v = q_one;
        buf_sr_in[i] = (int16_t)(q11 ? (v >> 3) : v);
    }
    return buf_sr_in;
}
