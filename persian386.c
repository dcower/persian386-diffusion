/*
 * PERSIAN386 - 386 / MS-DOS Fixed-Point Diffusion Model for Persian Cats
 *
 * Target:  Intel 80386 (no 387 FPU required), MS-DOS + DPMI (DJGPP / OpenWatcom), 8MB RAM
 * Model:   32x32 RGB Tiny U-Net, INT8 weights, Q8.8 INT16 activations, 20-step DDIM
 * RAM:     ~400 KB total (weights ~120 KB + activation buffers ~250 KB)
 *
 * Build (MS-DOS / DJGPP):
 *   gcc -O2 -march=i386 -Wall persian386.c -o PERSIAN.EXE
 *
 * Build (MS-DOS / OpenWatcom):
 *   wcl386 -3r -ox persian386.c -fe=PERSIAN.EXE
 *
 * Build (Host macOS/Linux for testing):
 *   cc -O2 -Wall persian386.c -o persian386
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "persian_v3.h"
#include "persian_v4.h"
#include "persian_v5.h"
#include "persian_v6.h"

#if defined(__DJGPP__)
  #include <dpmi.h>
  #include <pc.h>
  #include <sys/nearptr.h>
  #include <conio.h>
  #define DOS_VGA 1
#elif defined(__WATCOMC__)
  #include <i86.h>
  #include <conio.h>
  #define DOS_VGA 1
#else
  #define DOS_VGA 0
#endif

#define IMG_SIZE   32
#define MAX_STEPS  64
#define NUM_LAYERS 15
#define Q8_ONE     256
#define RELU6_MAX  (6 * Q8_ONE)  /* 1536 in Q8.8 */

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
    int32_t *scale_q16; /* [out_c] per-channel Q16.16 scale */
    int8_t  *weights;   /* [out_c * in_c * 9] */
    int32_t *bias;      /* [out_c] in Q8.8 */
    int16_t *time_bias; /* [ddim_steps * out_c] in Q8.8, or NULL */
} ConvLayer;

typedef struct {
    uint32_t in_c;
    uint32_t out_c;
    int32_t *scale_q16; /* [out_c] per-channel Q16.16 scale */
    int8_t  *weights;   /* [out_c * in_c] */
    int32_t *bias;      /* [out_c] in Q8.8 */
} Conv1x1;

typedef struct {
    uint32_t  ddim_steps;
    uint32_t  cfg_scale_q8; /* v2: >256 enables pure-integer CFG */
    uint32_t  flags;        /* v2: bit0=res, bit1=4x4attn, bit2=sr64, bit3=Q4.11, bit4=8x8attn, bit5=sr64diff, bit6=esr64 */
    DDIMStep  sched[MAX_STEPS];
    ConvLayer layers[NUM_LAYERS];
    Conv1x1   attn[4];      /* q,k,v,o when flags & 2 */
    ConvLayer sr[5];        /* 5-layer 1-step SR when flags & 4 */
    Conv1x1   attn8[4];     /* 8x8 self-attn when flags & 16 */
    uint32_t  sr_ddim_steps;
    DDIMStep  sr_sched[MAX_STEPS];
    ConvLayer sr_diff[5];   /* 5-layer cascaded 64x64 diffusion refiner when flags & 32 */
    ConvLayer esr[9];       /* 9-layer BN-free ESRGAN386-64 when flags & 64 */
} Model;

/* Dynamically allocated work buffers (reclaims ~1.45 MB static BSS for 8MB DOS headroom) */
static int16_t buf_x[3 * 32 * 32];
static int16_t buf_eps[3 * 32 * 32];
static int16_t buf_eps_u[3 * 32 * 32];
static int16_t *buf_sr_in = NULL;
static int16_t *buf_sr_x  = NULL;
static int16_t *buf_s1    = NULL;
static int16_t *buf_s2    = NULL;
static int16_t *buf_s3    = NULL;
static int16_t *buf_a     = NULL;
static int16_t *buf_b     = NULL;
static int16_t *v2_pool   = NULL;

static int alloc_v2_work(uint32_t flags) {
    size_t ab_elems = (flags & 4u) ? (64u * 64u * 64u) : (192u * 32u * 32u); /* 512KB vs 384KB */
    size_t total_elems = 3u * 64u * 64u + 6u * 64u * 64u
                       + 64u * 32u * 32u + 128u * 16u * 16u + 224u * 8u * 8u
                       + 2u * ab_elems;
    v2_pool = (int16_t *)malloc(total_elems * sizeof(int16_t));
    if (!v2_pool) return -1;
    int16_t *p = v2_pool;
    buf_sr_in = p; p += 3u * 64u * 64u;
    buf_sr_x  = p; p += 6u * 64u * 64u;
    buf_s1    = p; p += 64u * 32u * 32u;
    buf_s2    = p; p += 128u * 16u * 16u;
    buf_s3    = p; p += 224u * 8u * 8u;
    buf_a     = p; p += ab_elems;
    buf_b     = p;
    return 0;
}

/* ============================================================
 * Pure-Integer Gaussian PRNG (xorshift32 + Irwin-Hall n=12)
 * Sum of 12 uniforms on [-128, 127] has mean -6, so start at +6 for exact mean 0, std = 256 (1.0 in Q8.8)
 * ============================================================ */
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
    int i;
    for (i = 0; i < 12; i++) {
        int32_t u = (int32_t)(xorshift32() & 0xFFu) - 128;
        sum += u;
    }
    return (int16_t)sum;
}

/* ============================================================
 * Model Loader (PERSIAN.BIN)
 * ============================================================ */
static int load_model(const char *path, Model *m) {
    FILE *f = fopen(path, "rb");
    char magic[8];
    uint32_t version, num_layers, i;

    if (!f) {
        fprintf(stderr, "Error: cannot open %s\n", path);
        return -1;
    }
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "PCAT386\0", 8) != 0) {
        fprintf(stderr, "Error: invalid PERSIAN.BIN header\n");
        fclose(f);
        return -1;
    }
    if (fread(&version, 4, 1, f) != 1 ||
        fread(&m->ddim_steps, 4, 1, f) != 1 ||
        fread(&num_layers, 4, 1, f) != 1) {
        fclose(f);
        return -1;
    }
    if (m->ddim_steps > MAX_STEPS || num_layers != NUM_LAYERS || (version != 1 && version != 2)) {
        fprintf(stderr, "Error: unsupported model config\n");
        fclose(f);
        return -1;
    }
    if (version >= 2) {
        if (fread(&m->cfg_scale_q8, 4, 1, f) != 1 ||
            fread(&m->flags, 4, 1, f) != 1) {
            fclose(f);
            return -1;
        }
    } else {
        m->cfg_scale_q8 = 0;
        m->flags = 0;
    }
    if (fread(m->sched, sizeof(DDIMStep), m->ddim_steps, f) != m->ddim_steps) {
        fclose(f);
        return -1;
    }
    for (i = 0; i < NUM_LAYERS; i++) {
        ConvLayer *l = &m->layers[i];
        size_t w_cnt;
        if (fread(&l->in_c, 4, 1, f) != 1 ||
            fread(&l->out_c, 4, 1, f) != 1 ||
            fread(&l->has_time, 4, 1, f) != 1 ||
            fread(&l->has_relu6, 4, 1, f) != 1) {
            fclose(f);
            return -1;
        }
        w_cnt = (size_t)l->out_c * l->in_c * 9;
        l->scale_q16 = (int32_t *)malloc(l->out_c * sizeof(int32_t));
        l->weights = (int8_t *)malloc(w_cnt);
        l->bias = (int32_t *)malloc(l->out_c * sizeof(int32_t));
        if (!l->scale_q16 || !l->weights || !l->bias) {
            fprintf(stderr, "Error: out of memory\n");
            fclose(f);
            return -1;
        }
        if (fread(l->scale_q16, 4, l->out_c, f) != l->out_c ||
            fread(l->weights, 1, w_cnt, f) != w_cnt ||
            fread(l->bias, 4, l->out_c, f) != l->out_c) {
            fclose(f);
            return -1;
        }
        if (l->has_time) {
            size_t tb_sets = (m->cfg_scale_q8 > 256) ? 2u : 1u;
            size_t tb_cnt = (size_t)m->ddim_steps * l->out_c * tb_sets;
            l->time_bias = (int16_t *)malloc(tb_cnt * sizeof(int16_t));
            if (!l->time_bias || fread(l->time_bias, 2, tb_cnt, f) != tb_cnt) {
                fclose(f);
                return -1;
            }
        } else {
            l->time_bias = NULL;
        }
    }
    memset(m->attn, 0, sizeof(m->attn));
    if (m->flags & 2u) {
        for (i = 0; i < 4; i++) {
            Conv1x1 *a = &m->attn[i];
            size_t w_cnt;
            if (fread(&a->in_c, 4, 1, f) != 1 ||
                fread(&a->out_c, 4, 1, f) != 1) {
                fclose(f);
                return -1;
            }
            w_cnt = (size_t)a->out_c * a->in_c;
            a->scale_q16 = (int32_t *)malloc(a->out_c * sizeof(int32_t));
            a->weights = (int8_t *)malloc(w_cnt);
            a->bias = (int32_t *)malloc(a->out_c * sizeof(int32_t));
            if (!a->scale_q16 || !a->weights || !a->bias) {
                fprintf(stderr, "Error: out of memory (attn)\n");
                fclose(f);
                return -1;
            }
            if (fread(a->scale_q16, 4, a->out_c, f) != a->out_c ||
                fread(a->weights, 1, w_cnt, f) != w_cnt ||
                fread(a->bias, 4, a->out_c, f) != a->out_c) {
                fclose(f);
                return -1;
            }
        }
    }
    memset(m->sr, 0, sizeof(m->sr));
    if (m->flags & 4u) {
        for (i = 0; i < 5; i++) {
            ConvLayer *l = &m->sr[i];
            size_t w_cnt;
            if (fread(&l->in_c, 4, 1, f) != 1 ||
                fread(&l->out_c, 4, 1, f) != 1 ||
                fread(&l->has_time, 4, 1, f) != 1 ||
                fread(&l->has_relu6, 4, 1, f) != 1) {
                fclose(f);
                return -1;
            }
            w_cnt = (size_t)l->out_c * l->in_c * 9;
            l->scale_q16 = (int32_t *)malloc(l->out_c * sizeof(int32_t));
            l->weights = (int8_t *)malloc(w_cnt);
            l->bias = (int32_t *)malloc(l->out_c * sizeof(int32_t));
            l->time_bias = NULL;
            if (!l->scale_q16 || !l->weights || !l->bias) {
                fprintf(stderr, "Error: out of memory (sr)\n");
                fclose(f);
                return -1;
            }
            if (fread(l->scale_q16, 4, l->out_c, f) != l->out_c ||
                fread(l->weights, 1, w_cnt, f) != w_cnt ||
                fread(l->bias, 4, l->out_c, f) != l->out_c) {
                fclose(f);
                return -1;
            }
        }
    }
    memset(m->attn8, 0, sizeof(m->attn8));
    if (m->flags & 16u) {
        for (i = 0; i < 4; i++) {
            Conv1x1 *a = &m->attn8[i];
            size_t w_cnt;
            if (fread(&a->in_c, 4, 1, f) != 1 || fread(&a->out_c, 4, 1, f) != 1) { fclose(f); return -1; }
            w_cnt = (size_t)a->out_c * a->in_c;
            a->scale_q16 = (int32_t *)malloc(a->out_c * sizeof(int32_t));
            a->weights = (int8_t *)malloc(w_cnt);
            a->bias = (int32_t *)malloc(a->out_c * sizeof(int32_t));
            if (!a->scale_q16 || !a->weights || !a->bias ||
                fread(a->scale_q16, 4, a->out_c, f) != a->out_c ||
                fread(a->weights, 1, w_cnt, f) != w_cnt ||
                fread(a->bias, 4, a->out_c, f) != a->out_c) { fclose(f); return -1; }
        }
    }
    m->sr_ddim_steps = 0;
    memset(m->sr_diff, 0, sizeof(m->sr_diff));
    if (m->flags & 32u) {
        if (fread(&m->sr_ddim_steps, 4, 1, f) != 1 || m->sr_ddim_steps > MAX_STEPS ||
            fread(m->sr_sched, sizeof(DDIMStep), m->sr_ddim_steps, f) != m->sr_ddim_steps) { fclose(f); return -1; }
        for (i = 0; i < 5; i++) {
            ConvLayer *l = &m->sr_diff[i];
            size_t w_cnt;
            if (fread(&l->in_c, 4, 1, f) != 1 || fread(&l->out_c, 4, 1, f) != 1 ||
                fread(&l->has_time, 4, 1, f) != 1 || fread(&l->has_relu6, 4, 1, f) != 1) { fclose(f); return -1; }
            w_cnt = (size_t)l->out_c * l->in_c * 9;
            l->scale_q16 = (int32_t *)malloc(l->out_c * sizeof(int32_t));
            l->weights = (int8_t *)malloc(w_cnt);
            l->bias = (int32_t *)malloc(l->out_c * sizeof(int32_t));
            if (!l->scale_q16 || !l->weights || !l->bias ||
                fread(l->scale_q16, 4, l->out_c, f) != l->out_c ||
                fread(l->weights, 1, w_cnt, f) != w_cnt ||
                fread(l->bias, 4, l->out_c, f) != l->out_c) { fclose(f); return -1; }
            if (l->has_time) {
                size_t tb_cnt = (size_t)m->sr_ddim_steps * l->out_c;
                l->time_bias = (int16_t *)malloc(tb_cnt * sizeof(int16_t));
                if (!l->time_bias || fread(l->time_bias, 2, tb_cnt, f) != tb_cnt) { fclose(f); return -1; }
            } else { l->time_bias = NULL; }
        }
    }
    memset(m->esr, 0, sizeof(m->esr));
    if (m->flags & 64u) {
        for (i = 0; i < 9; i++) {
            ConvLayer *l = &m->esr[i];
            size_t w_cnt;
            if (fread(&l->in_c, 4, 1, f) != 1 || fread(&l->out_c, 4, 1, f) != 1 ||
                fread(&l->has_time, 4, 1, f) != 1 || fread(&l->has_relu6, 4, 1, f) != 1) { fclose(f); return -1; }
            w_cnt = (size_t)l->out_c * l->in_c * 9;
            l->scale_q16 = (int32_t *)malloc(l->out_c * sizeof(int32_t));
            l->weights = (int8_t *)malloc(w_cnt);
            l->bias = (int32_t *)malloc(l->out_c * sizeof(int32_t));
            l->time_bias = NULL;
            if (!l->scale_q16 || !l->weights || !l->bias ||
                fread(l->scale_q16, 4, l->out_c, f) != l->out_c ||
                fread(l->weights, 1, w_cnt, f) != w_cnt ||
                fread(l->bias, 4, l->out_c, f) != l->out_c) { fclose(f); return -1; }
        }
    }
    fclose(f);
    return 0;
}

static void free_model(Model *m) {
    int i;
    for (i = 0; i < NUM_LAYERS; i++) {
        free(m->layers[i].scale_q16); free(m->layers[i].weights);
        free(m->layers[i].bias); free(m->layers[i].time_bias);
    }
    for (i = 0; i < 4; i++) {
        free(m->attn[i].scale_q16); free(m->attn[i].weights); free(m->attn[i].bias);
        free(m->attn8[i].scale_q16); free(m->attn8[i].weights); free(m->attn8[i].bias);
    }
    for (i = 0; i < 5; i++) {
        free(m->sr[i].scale_q16); free(m->sr[i].weights); free(m->sr[i].bias);
        free(m->sr_diff[i].scale_q16); free(m->sr_diff[i].weights);
        free(m->sr_diff[i].bias); free(m->sr_diff[i].time_bias);
    }
    for (i = 0; i < 9; i++) {
        free(m->esr[i].scale_q16); free(m->esr[i].weights); free(m->esr[i].bias);
    }
}

/* ============================================================
 * Fixed-Point 3x3 Convolution (INT8 weights, Q8.8 INT16 I/O)
 * ============================================================ */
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
    int oc, ic, y, x, ky, kx;
    int in_c = (int)l->in_c;
    int out_c = (int)l->out_c;
    int hw = H * W;

    for (oc = 0; oc < out_c; oc++) {
        int32_t scale = l->scale_q16[oc];
        int32_t bias = l->bias[oc];
        if (l->has_time) {
            bias += (int32_t)l->time_bias[(tb_offset + step_idx) * out_c + oc];
        }
        const int8_t *w_oc = l->weights + (size_t)oc * in_c * 9;
        int16_t *out_oc = out + oc * hw;
        const int16_t *res_oc = add_res ? (in + oc * hw) : NULL;

        for (y = 0; y < H; y++) {
            for (x = 0; x < W; x++) {
                int32_t acc = 0;
                for (ic = 0; ic < in_c; ic++) {
                    const int16_t *in_ic = in + ic * hw;
                    const int8_t *w_k = w_oc + ic * 9;
                    for (ky = -1; ky <= 1; ky++) {
                        int iy = y + ky;
                        if ((unsigned)iy < (unsigned)H) {
                            int row_off = iy * W;
                            const int8_t *w_row = w_k + (ky + 1) * 3;
                            for (kx = -1; kx <= 1; kx++) {
                                int ix = x + kx;
                                if ((unsigned)ix < (unsigned)W) {
                                    acc += (int32_t)in_ic[row_off + ix] * (int32_t)w_row[kx + 1];
                                }
                            }
                        }
                    }
                }
                /* Rescale using 64-bit intermediate (once per pixel) */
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
    int c, y, x;
    int H2 = H >> 1, W2 = W >> 1;
    int hw = H * W, hw2 = H2 * W2;
    for (c = 0; c < C; c++) {
        const int16_t *src = in + c * hw;
        int16_t *dst = out + c * hw2;
        for (y = 0; y < H2; y++) {
            int sy = y << 1;
            for (x = 0; x < W2; x++) {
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
    int c, y, x;
    int H2 = H << 1, W2 = W << 1;
    int hw = H * W, hw2 = H2 * W2;
    for (c = 0; c < C; c++) {
        const int16_t *src = in + c * hw;
        int16_t *dst = out + c * hw2;
        for (y = 0; y < H; y++) {
            int dy = y << 1;
            for (x = 0; x < W; x++) {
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

/* 256-entry integer LUT: round(256 * exp(-k / 32.0)) for k = 0..255 */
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
    int oc, ic, i;
    int in_c = (int)l->in_c;
    int out_c = (int)l->out_c;
    for (oc = 0; oc < out_c; oc++) {
        int32_t scale = l->scale_q16[oc];
        int32_t bias = l->bias[oc];
        const int8_t *w_oc = l->weights + (size_t)oc * in_c;
        int16_t *out_oc = out + oc * N;
        for (i = 0; i < N; i++) {
            int32_t acc = 0;
            for (ic = 0; ic < in_c; ic++) {
                acc += (int32_t)in[ic * N + i] * (int32_t)w_oc[ic];
            }
            int32_t val = (int32_t)(((int64_t)acc * (int64_t)scale) >> 16) + bias;
            if (val < -32768) val = -32768;
            else if (val > 32767) val = 32767;
            out_oc[i] = (int16_t)val;
        }
    }
}

/* Pure-integer self-attention (N=16 for 4x4, N=64 for 8x8, C_attn up to 128)
 * Aliases scratch inside tmp_out + 16384 (<=64KB inside 384-512KB buf_a/b -> 0 static BSS!) */
static void self_attn_int8(const Model *m, int16_t *x, int16_t *tmp_out, int C, int N, const Conv1x1 *attn) {
    int16_t *q_buf   = tmp_out + 16384; /* 32 KB offset (past C*N <= 28 KB) */
    int16_t *k_buf   = q_buf + 8192;
    int16_t *v_buf   = k_buf + 8192;
    int16_t *ctx_buf = v_buf + 8192;
    int i, j, d, c;
    int c_attn = (int)attn[0].out_c;
    int q11 = (m->flags & 8u) ? 1 : 0;
    int score_shift = q11 ? 14 : 11;
    int diff_shift  = q11 ? 6  : 3;
    int relu6_max   = q11 ? (6 * 2048) : RELU6_MAX;

    conv1x1_int8(x, q_buf, N, &attn[0]);
    conv1x1_int8(x, k_buf, N, &attn[1]);
    conv1x1_int8(x, v_buf, N, &attn[2]);

    for (i = 0; i < N; i++) {
        int32_t scores[64], w[64];
        int32_t max_s = -2147483647, sum_w = 0;
        for (j = 0; j < N; j++) {
            int64_t dot = 0;
            for (d = 0; d < c_attn; d++) {
                dot += (int64_t)q_buf[d * N + i] * (int64_t)k_buf[d * N + j];
            }
            scores[j] = (int32_t)(dot >> score_shift);
            if (scores[j] > max_s) max_s = scores[j];
        }
        for (j = 0; j < N; j++) {
            int32_t diff = (max_s - scores[j]) >> diff_shift;
            w[j] = (diff >= 256) ? 0 : (int32_t)EXP_LUT[diff];
            sum_w += w[j];
        }
        if (sum_w <= 0) sum_w = 1;
        for (d = 0; d < c_attn; d++) {
            int32_t acc = 0;
            for (j = 0; j < N; j++) acc += w[j] * (int32_t)v_buf[d * N + j];
            int32_t val = (acc >= 0) ? ((acc + (sum_w >> 1)) / sum_w) : ((acc - (sum_w >> 1)) / sum_w);
            if (val < -32768) val = -32768;
            else if (val > 32767) val = 32767;
            ctx_buf[d * N + i] = (int16_t)val;
        }
    }

    conv1x1_int8(ctx_buf, tmp_out, N, &attn[3]);
    for (c = 0; c < C * N; c++) {
        int32_t val = (int32_t)x[c] + (int32_t)tmp_out[c];
        if (val < 0) val = 0;
        else if (val > relu6_max) val = relu6_max;
        x[c] = (int16_t)val;
    }
}

/* ============================================================
 * 4-Level U-Net Forward Pass (Pure Fixed-Point, 32->16->8->4)
 * Supports dynamic widths (24->48->96->128 or 32->64->128->192 or 48->96->160->256),
 * optional residual skips on _b layers (flags & 1), and 4x4 self-attn (flags & 2).
 * ============================================================ */
static void unet_forward(const Model *m, const int16_t *x_in, int16_t *eps_out, int step, int tb_offset) {
    int c1 = (int)m->layers[1].out_c;
    int c2 = (int)m->layers[3].out_c;
    int c3 = (int)m->layers[5].out_c;
    int c4 = (int)m->layers[7].out_c;
    int res = (int)(m->flags & 1u);
    int r6  = (m->flags & 8u) ? (6 * 2048) : RELU6_MAX;

    /* Encoder level 1 (32x32): 3 -> c1 -> c1 (s1) */
    conv3x3_int8(x_in,  buf_b,  32, 32, &m->layers[0], step, tb_offset, 0, r6);
    conv3x3_int8(buf_b, buf_s1, 32, 32, &m->layers[1], step, tb_offset, res, r6);
    avgpool2x2(buf_s1, buf_a, c1, 32, 32);

    /* Encoder level 2 (16x16): c1 -> c2 -> c2 (s2) */
    conv3x3_int8(buf_a, buf_b,  16, 16, &m->layers[2], step, tb_offset, 0, r6);
    conv3x3_int8(buf_b, buf_s2, 16, 16, &m->layers[3], step, tb_offset, res, r6);
    avgpool2x2(buf_s2, buf_a, c2, 16, 16);

    /* Encoder level 3 (8x8): c2 -> c3 -> c3 (s3) */
    conv3x3_int8(buf_a, buf_b,  8, 8, &m->layers[4], step, tb_offset, 0, r6);
    conv3x3_int8(buf_b, buf_s3, 8, 8, &m->layers[5], step, tb_offset, res, r6);
    avgpool2x2(buf_s3, buf_a, c3, 8, 8);

    /* Bottleneck (4x4): c3 -> c4 -> c4 (+ optional 4x4 pure-integer self-attn) */
    conv3x3_int8(buf_a, buf_b, 4, 4, &m->layers[6], step, tb_offset, 0, r6);
    conv3x3_int8(buf_b, buf_a, 4, 4, &m->layers[7], step, tb_offset, res, r6);
    if (m->flags & 2u) {
        self_attn_int8(m, buf_a, buf_b, c4, 16, m->attn);
    }

    /* Decoder level 3 (8x8): upsample(c4) + concat(s3:c3) -> c3 -> c3 (+ optional 8x8 self-attn) */
    upsample2x_nearest(buf_a, buf_b, c4, 4, 4);
    memcpy(buf_b + c4 * 8 * 8, buf_s3, (size_t)c3 * 8 * 8 * sizeof(int16_t));
    conv3x3_int8(buf_b, buf_a, 8, 8, &m->layers[8], step, tb_offset, 0, r6);
    conv3x3_int8(buf_a, buf_b, 8, 8, &m->layers[9], step, tb_offset, res, r6);
    if (m->flags & 16u) {
        self_attn_int8(m, buf_b, buf_a, c3, 64, m->attn8);
    }

    /* Decoder level 2 (16x16): upsample(c3) + concat(s2:c2) -> c2 -> c2 */
    upsample2x_nearest(buf_b, buf_a, c3, 8, 8);
    memcpy(buf_a + c3 * 16 * 16, buf_s2, (size_t)c2 * 16 * 16 * sizeof(int16_t));
    conv3x3_int8(buf_a, buf_b, 16, 16, &m->layers[10], step, tb_offset, 0, r6);
    conv3x3_int8(buf_b, buf_a, 16, 16, &m->layers[11], step, tb_offset, res, r6);

    /* Decoder level 1 (32x32): upsample(c2) + concat(s1:c1) -> c1 -> c1 */
    upsample2x_nearest(buf_a, buf_b, c2, 16, 16);
    memcpy(buf_b + c2 * 32 * 32, buf_s1, (size_t)c1 * 32 * 32 * sizeof(int16_t));
    conv3x3_int8(buf_b, buf_a, 32, 32, &m->layers[12], step, tb_offset, 0, r6);
    conv3x3_int8(buf_a, buf_b, 32, 32, &m->layers[13], step, tb_offset, res, r6);

    /* Output conv (32x32): c1 -> 3 */
    conv3x3_int8(buf_b, eps_out, 32, 32, &m->layers[14], step, tb_offset, 0, r6);
}

/* ============================================================
 * Pure-Integer 2x Super-Resolution Refiner (32x32 -> 64x64)
 * ============================================================ */
static void ddim_step_n(int16_t *x, const int16_t *eps, const DDIMStep *s, int is_last, int q_one, int n) {
    int i;
    for (i = 0; i < n; i++) {
        int32_t xv = (int32_t)x[i];
        int32_t ev = (int32_t)eps[i];
        int32_t num = xv - (int32_t)(((int64_t)s->sqrt_om_a_t * ev) >> 16);
        int32_t x0  = (int32_t)(((int64_t)num * s->inv_sqrt_a_t) >> 16);
        if (x0 < -q_one) x0 = -q_one;
        else if (x0 > q_one) x0 = q_one;

        if (is_last) {
            x[i] = (int16_t)x0;
        } else {
            int32_t xn = (int32_t)(((int64_t)s->sqrt_a_next * x0
                                  + (int64_t)s->sqrt_om_a_next * ev) >> 16);
            if (xn < -32768) xn = -32768;
            else if (xn > 32767) xn = 32767;
            x[i] = (int16_t)xn;
        }
    }
}

static void upsample2x_bilinear(const int16_t *in, int16_t *out, int C, int H, int W) {
    int c, oy, ox;
    int H2 = H << 1, W2 = W << 1;
    int hw = H * W, hw2 = H2 * W2;
    for (c = 0; c < C; c++) {
        const int16_t *src = in + c * hw;
        int16_t *dst = out + c * hw2;
        for (oy = 0; oy < H2; oy++) {
            int y0 = oy >> 1;
            int y1 = (oy & 1) ? (y0 + 1) : (y0 - 1);
            if (y1 < 0) y1 = 0;
            else if (y1 >= H) y1 = H - 1;
            const int16_t *r0 = src + y0 * W;
            const int16_t *r1 = src + y1 * W;
            int16_t *drow = dst + oy * W2;
            for (ox = 0; ox < W2; ox++) {
                int x0 = ox >> 1;
                int x1 = (ox & 1) ? (x0 + 1) : (x0 - 1);
                if (x1 < 0) x1 = 0;
                else if (x1 >= W) x1 = W - 1;
                int32_t v = 9 * (int32_t)r0[x0] + 3 * (int32_t)r0[x1]
                          + 3 * (int32_t)r1[x0] +     (int32_t)r1[x1] + 8;
                drow[ox] = (int16_t)(v >> 4);
            }
        }
    }
}

static void pixel_shuffle_2x(const int16_t *in, int16_t *out, int out_c, int H, int W) {
    int oc, dy, dx, y, x;
    int H2 = H << 1, W2 = W << 1;
    int hw = H * W, hw2 = H2 * W2;
    for (oc = 0; oc < out_c; oc++) {
        int16_t *dst = out + oc * hw2;
        for (dy = 0; dy < 2; dy++) {
            for (dx = 0; dx < 2; dx++) {
                const int16_t *src = in + (oc * 4 + dy * 2 + dx) * hw;
                for (y = 0; y < H; y++) {
                    int16_t *drow = dst + (y * 2 + dy) * W2 + dx;
                    const int16_t *srow = src + y * W;
                    for (x = 0; x < W; x++) drow[x * 2] = srow[x];
                }
            }
        }
    }
}

static void sr_upscale_2x(const Model *m, const int16_t *x32, int16_t *out64) {
    int i;
    int q11 = (m->flags & 8u) ? 1 : 0;
    int q_one = q11 ? 2048 : Q8_ONE;
    int r6    = q11 ? (6 * 2048) : RELU6_MAX;
    if (m->flags & 64u) {
        /* BN-free ESRGAN386-64: 5x 64ch res @ 32x32 -> PixelShuffle 2x -> 2x HR convs @ 64x64 + bilinear skip */
        upsample2x_bilinear(x32, out64, 3, 32, 32);
        conv3x3_int8(x32,   buf_a, 32, 32, &m->esr[0], 0, 0, 0, r6);
        conv3x3_int8(buf_a, buf_b, 32, 32, &m->esr[1], 0, 0, 2, r6);
        conv3x3_int8(buf_b, buf_a, 32, 32, &m->esr[2], 0, 0, 2, r6);
        conv3x3_int8(buf_a, buf_b, 32, 32, &m->esr[3], 0, 0, 2, r6);
        conv3x3_int8(buf_b, buf_a, 32, 32, &m->esr[4], 0, 0, 2, r6);
        conv3x3_int8(buf_a, buf_b, 32, 32, &m->esr[5], 0, 0, 2, r6);
        conv3x3_int8(buf_b, buf_a, 32, 32, &m->esr[6], 0, 0, 0, r6);
        pixel_shuffle_2x(buf_a, buf_b, 32, 32, 32);
        conv3x3_int8(buf_b, buf_a, 64, 64, &m->esr[7], 0, 0, 0, r6);
        conv3x3_int8(buf_a, buf_b, 64, 64, &m->esr[8], 0, 0, 0, r6);
        for (i = 0; i < 3 * 64 * 64; i++) {
            int32_t v = (int32_t)out64[i] + (int32_t)buf_b[i];
            if (v < -q_one) v = -q_one;
            else if (v > q_one) v = q_one;
            out64[i] = (int16_t)v;
        }
        return;
    }
    if (m->flags & 32u) {
        uint32_t s;
        upsample2x_nearest(x32, buf_sr_x + 3 * 64 * 64, 3, 32, 32);
        for (i = 0; i < 3 * 64 * 64; i++) {
            int16_t g = rand_gauss_q88();
            buf_sr_x[i] = q11 ? (int16_t)(g << 3) : g;
        }
        for (s = 0; s < m->sr_ddim_steps; s++) {
            conv3x3_int8(buf_sr_x, buf_a, 64, 64, &m->sr_diff[0], (int)s, 0, 0, r6);
            conv3x3_int8(buf_a,    buf_b, 64, 64, &m->sr_diff[1], (int)s, 0, 1, r6);
            conv3x3_int8(buf_b,    buf_a, 64, 64, &m->sr_diff[2], (int)s, 0, 1, r6);
            conv3x3_int8(buf_a,    buf_b, 64, 64, &m->sr_diff[3], (int)s, 0, 1, r6);
            conv3x3_int8(buf_b,    buf_a, 64, 64, &m->sr_diff[4], (int)s, 0, 0, r6);
            ddim_step_n(buf_sr_x, buf_a, &m->sr_sched[s], (s == m->sr_ddim_steps - 1), q_one, 3 * 64 * 64);
        }
        memcpy(out64, buf_sr_x, 3 * 64 * 64 * sizeof(int16_t));
        return;
    }
    upsample2x_nearest(x32, out64, 3, 32, 32);
    conv3x3_int8(out64, buf_a, 64, 64, &m->sr[0], 0, 0, 0, r6);
    conv3x3_int8(buf_a, buf_b, 64, 64, &m->sr[1], 0, 0, 1, r6);
    conv3x3_int8(buf_b, buf_a, 64, 64, &m->sr[2], 0, 0, 1, r6);
    conv3x3_int8(buf_a, buf_b, 64, 64, &m->sr[3], 0, 0, 1, r6);
    conv3x3_int8(buf_b, buf_a, 64, 64, &m->sr[4], 0, 0, 0, r6);
    for (i = 0; i < 3 * 64 * 64; i++) {
        int32_t v = (int32_t)out64[i] + (int32_t)buf_a[i];
        if (v < -q_one) v = -q_one;
        else if (v > q_one) v = q_one;
        out64[i] = (int16_t)v;
    }
}

static void ddim_step(int16_t *x, const int16_t *eps, const DDIMStep *s, int is_last, int q_one) {
    ddim_step_n(x, eps, s, is_last, q_one, 3 * 32 * 32);
}

/* ============================================================
 * VGA Mode 13h Display (MS-DOS Only, 320x200x256, 6x6x6 RGB)
 * ============================================================ */
#if DOS_VGA
static uint8_t *vga_mem = NULL;

static void vga_init(void) {
    int r, g, b, idx = 0;
#if defined(__DJGPP__)
    __dpmi_regs regs;
    regs.x.ax = 0x0013;
    __dpmi_int(0x10, &regs);
    __djgpp_nearptr_enable();
    vga_mem = (uint8_t *)(0xA0000 + __djgpp_conventional_base);
#elif defined(__WATCOMC__)
    union REGS regs;
    regs.w.ax = 0x0013;
    int386(0x10, &regs, &regs);
    vga_mem = (uint8_t *)0xA0000;
#endif
    /* Set 6x6x6 RGB color cube in palette entries 0..215 */
    outp(0x3C8, 0);
    for (r = 0; r < 6; r++) {
        for (g = 0; g < 6; g++) {
            for (b = 0; b < 6; b++) {
                outp(0x3C9, (r * 63) / 5);
                outp(0x3C9, (g * 63) / 5);
                outp(0x3C9, (b * 63) / 5);
                idx++;
            }
        }
    }
    memset(vga_mem, 0, 320 * 200);
}

typedef struct {
    uint8_t r, g, b;
    uint16_t idx;
} VgaPix;

/* Renders 32x32 (6x), 64x64 (3x), or 128x128 (native 1:1) with adaptive 256-color median-cut
 * + 2x2 Bayer dither on 6-bit VGA DAC. Uses caller-provided scratch (>=220KB, 0 static BSS!). */
static void vga_present(const int16_t *x_q, int sz, int q_one, void *scratch) {
    static const int bayer2x2[2][2] = { { 0, 2 }, { 3, 1 } };
    VgaPix  *pix    = (VgaPix *)scratch;
    VgaPix  *tmp    = pix + 16384;
    uint8_t *mapped = (uint8_t *)(tmp + 16384);
    int b_lo[256], b_hi[256];
    int n_buckets = 1;
    int plane = sz * sz;
    int zoom = (sz == 128) ? 1 : ((sz == 64) ? 3 : 6);
    int disp = sz * zoom;
    int ox = (320 - disp) / 2;
    int oy = (200 - disp) / 2;
    int i, y, x, dy, dx, level, b;
    int denom = q_one << 1;

    /* Extract pixels into 6-bit VGA DAC space (0..63) with subtle 2x2 Bayer dither */
    for (y = 0; y < sz; y++) {
        for (x = 0; x < sz; x++) {
            i = y * sz + x;
            int d = (bayer2x2[y & 1][x & 1] * denom) >> 2;
            int r  = (((int)x_q[0 * plane + i] + q_one) * 63 + d) / denom;
            int g  = (((int)x_q[1 * plane + i] + q_one) * 63 + d) / denom;
            int bl = (((int)x_q[2 * plane + i] + q_one) * 63 + d) / denom;
            if (r < 0) r = 0; else if (r > 63) r = 63;
            if (g < 0) g = 0; else if (g > 63) g = 63;
            if (bl < 0) bl = 0; else if (bl > 63) bl = 63;
            pix[i].r = (uint8_t)r;
            pix[i].g = (uint8_t)g;
            pix[i].b = (uint8_t)bl;
            pix[i].idx = (uint16_t)i;
        }
    }

    /* 8-level pure-integer median-cut -> 256 adaptive VGA DAC colors */
    b_lo[0] = 0; b_hi[0] = plane;
    for (level = 0; level < 8; level++) {
        int cur = n_buckets;
        for (b = 0; b < cur; b++) {
            int lo = b_lo[b], hi = b_hi[b];
            int mid = (lo + hi) >> 1;
            int rmin = 63, rmax = 0, gmin = 63, gmax = 0, bmin = 63, bmax = 0;
            int ch, cnt[64], pos[64];
            for (i = lo; i < hi; i++) {
                if (pix[i].r < rmin) rmin = pix[i].r;
                if (pix[i].r > rmax) rmax = pix[i].r;
                if (pix[i].g < gmin) gmin = pix[i].g;
                if (pix[i].g > gmax) gmax = pix[i].g;
                if (pix[i].b < bmin) bmin = pix[i].b;
                if (pix[i].b > bmax) bmax = pix[i].b;
            }
            if ((rmax - rmin) >= (gmax - gmin) && (rmax - rmin) >= (bmax - bmin)) ch = 0;
            else if ((gmax - gmin) >= (bmax - bmin)) ch = 1;
            else ch = 2;

            /* O(N) counting sort on 6-bit channel (0..63) */
            memset(cnt, 0, sizeof(cnt));
            for (i = lo; i < hi; i++) {
                int v = (ch == 0) ? pix[i].r : ((ch == 1) ? pix[i].g : pix[i].b);
                cnt[v]++;
            }
            pos[0] = lo;
            for (i = 1; i < 64; i++) pos[i] = pos[i - 1] + cnt[i - 1];
            for (i = lo; i < hi; i++) {
                int v = (ch == 0) ? pix[i].r : ((ch == 1) ? pix[i].g : pix[i].b);
                tmp[pos[v]++] = pix[i];
            }
            memcpy(&pix[lo], &tmp[lo], (size_t)(hi - lo) * sizeof(VgaPix));

            b_lo[b] = lo; b_hi[b] = mid;
            b_lo[n_buckets] = mid; b_hi[n_buckets] = hi;
            n_buckets++;
        }
    }

    /* Program all 256 adaptive VGA DAC registers (0..255) & map pixels */
    outp(0x3C8, 0);
    for (b = 0; b < 256; b++) {
        int lo = b_lo[b], hi = b_hi[b], cnt = hi - lo;
        int sr = 0, sg = 0, sb = 0;
        for (i = lo; i < hi; i++) {
            sr += pix[i].r; sg += pix[i].g; sb += pix[i].b;
            mapped[pix[i].idx] = (uint8_t)b;
        }
        if (cnt > 0) {
            outp(0x3C9, sr / cnt);
            outp(0x3C9, sg / cnt);
            outp(0x3C9, sb / cnt);
        } else {
            outp(0x3C9, 0); outp(0x3C9, 0); outp(0x3C9, 0);
        }
    }

    /* Blit centered 192x192 to VGA Mode 13h framebuffer (0xA0000) */
    for (y = 0; y < sz; y++) {
        for (x = 0; x < sz; x++) {
            uint8_t col = mapped[y * sz + x];
            for (dy = 0; dy < zoom; dy++) {
                uint8_t *row = vga_mem + (oy + y * zoom + dy) * 320 + ox + x * zoom;
                for (dx = 0; dx < zoom; dx++) row[dx] = col;
            }
        }
    }
}

static void vga_close(void) {
#if defined(__DJGPP__)
    __dpmi_regs regs;
    regs.x.ax = 0x0003;
    __dpmi_int(0x10, &regs);
#elif defined(__WATCOMC__)
    union REGS regs;
    regs.w.ax = 0x0003;
    int386(0x10, &regs, &regs);
#endif
}
#endif

/* ============================================================
 * 24-bit BMP Writer (CAT.BMP — 32x32 or 64x64)
 * ============================================================ */
static int save_bmp(const char *path, const int16_t *x_q88, int sz, int q_one) {
    FILE *f = fopen(path, "wb");
    uint8_t hdr[54];
    int y, x;
    int plane = sz * sz;
    int shift = (q_one == 2048) ? 4 : 1;
    uint32_t data_size = (uint32_t)(sz * sz * 3);
    uint32_t file_size = 54 + data_size;

    if (!f) return -1;
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = 'B'; hdr[1] = 'M';
    hdr[2] = (uint8_t)(file_size & 0xFF);
    hdr[3] = (uint8_t)((file_size >> 8) & 0xFF);
    hdr[4] = (uint8_t)((file_size >> 16) & 0xFF);
    hdr[5] = (uint8_t)((file_size >> 24) & 0xFF);
    hdr[10] = 54;
    hdr[14] = 40;
    hdr[18] = (uint8_t)sz; /* width */
    hdr[22] = (uint8_t)sz; /* height */
    hdr[26] = 1;  /* planes */
    hdr[28] = 24; /* bpp */
    hdr[34] = (uint8_t)(data_size & 0xFF);
    hdr[35] = (uint8_t)((data_size >> 8) & 0xFF);
    hdr[36] = (uint8_t)((data_size >> 16) & 0xFF);
    hdr[37] = (uint8_t)((data_size >> 24) & 0xFF);
    fwrite(hdr, 1, 54, f);

    for (y = sz - 1; y >= 0; y--) {
        for (x = 0; x < sz; x++) {
            int r = ((int)x_q88[0 * plane + y * sz + x] + q_one) >> shift;
            int g = ((int)x_q88[1 * plane + y * sz + x] + q_one) >> shift;
            int b = ((int)x_q88[2 * plane + y * sz + x] + q_one) >> shift;
            uint8_t bgr[3];
            bgr[0] = (uint8_t)(b < 0 ? 0 : (b > 255 ? 255 : b));
            bgr[1] = (uint8_t)(g < 0 ? 0 : (g > 255 ? 255 : g));
            bgr[2] = (uint8_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
            fwrite(bgr, 1, 3, f);
        }
    }
    fclose(f);
    return 0;
}

static int parse_class_arg(const char *arg) {
    if (!arg || !arg[0]) return 1;
    if (strcmp(arg, "any") == 0 || strcmp(arg, "all") == 0) return 1;
    if (strcmp(arg, "white") == 0 || strcmp(arg, "cream") == 0) return 3;
    if (strcmp(arg, "ginger") == 0 || strcmp(arg, "orange") == 0) return 4;
    if (strcmp(arg, "silver") == 0 || strcmp(arg, "gray") == 0 || strcmp(arg, "grey") == 0) return 5;
    if (strcmp(arg, "black") == 0 || strcmp(arg, "smoke") == 0) return 6;
    if (strcmp(arg, "calico") == 0 || strcmp(arg, "bicolor") == 0) return 7;
    return (int)strtol(arg, NULL, 10);
}

static int run_v3(const char *weights_path, const char *out_path, uint32_t seed, int cls_id) {
    FILE *f = fopen(weights_path, "rb");
    uint8_t hdr80[80];
    uint8_t *bin_buf;
    size_t flen, load_len;
    uint32_t flags_v3 = 0, stage1_bytes = 0, stage2_bytes = 0;
    ModelV3 m, bad_m;
    WorkV3 wk;
    int16_t *work_mem, *out_rgb;
    uint32_t i, s;
    int out_sz;

    if (!f) { fprintf(stderr, "Error: cannot open %s\n", weights_path); return 1; }
    fseek(f, 0, SEEK_END);
    flen = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    if (flen < 72 || fread(hdr80, 1, (flen >= 80) ? 80 : 72, f) < 72) {
        fprintf(stderr, "Error: truncated %s\n", weights_path);
        fclose(f); return 1;
    }
    flags_v3 = v3_read_u32(hdr80 + 8 + 14 * 4);
    load_len = flen;
    if (flags_v3 & 4u) {
        if (flen < 80) { fclose(f); return 1; }
        stage1_bytes = v3_read_u32(hdr80 + 72);
        stage2_bytes = v3_read_u32(hdr80 + 76);
        if (stage1_bytes < 80 || stage1_bytes + stage2_bytes > flen) {
            fprintf(stderr, "Error: invalid stage1/stage2 sizes (%lu + %lu > %lu)\n",
                    (unsigned long)stage1_bytes, (unsigned long)stage2_bytes, (unsigned long)flen);
            fclose(f); return 1;
        }
        /* Phase-Level Disk Streaming: ONLY load Stage-1 U-Net weights into RAM! */
        load_len = stage1_bytes;
    }

    fseek(f, 0, SEEK_SET);
    bin_buf = (uint8_t *)malloc(load_len);
    if (!bin_buf || fread(bin_buf, 1, load_len, f) != load_len) {
        fprintf(stderr, "Error: failed to read %s (%lu bytes)\n", weights_path, (unsigned long)load_len);
        free(bin_buf); fclose(f); return 1;
    }
    if (!(flags_v3 & 4u)) { fclose(f); f = NULL; }

    if (v3_init_model_ex(bin_buf, load_len, &m, &bad_m) != 0) {
        fprintf(stderr, "Error: invalid PERSIAN.BIN v3\n");
        free(bin_buf); if (f) fclose(f); return 1;
    }
    if (cls_id < 0 || (uint32_t)cls_id >= m.num_classes) cls_id = 1;

    /* Single contiguous ~992 KB work allocation (pool:640K + skips:220K + rf:120K + w_tmp:12K) */
    size_t n_work = 327680u + 65536u + 32768u + 14336u + 5u * 12288u + 6144u;
    work_mem = (int16_t *)malloc(n_work * sizeof(int16_t));
    if (!work_mem) {
        fprintf(stderr, "Error: out of memory (v3 work)\n");
        free(bin_buf); if (f) fclose(f); return 1;
    }
    int16_t *p = work_mem;
    wk.pool  = p; p += 327680u;
    wk.s1    = p; p += 65536u;
    wk.s2    = p; p += 32768u;
    wk.s3    = p; p += 14336u;
    wk.x     = p; p += 12288u;
    wk.v1    = p; p += 12288u;
    wk.v2    = p; p += 12288u;
    wk.v_u   = p; p += 12288u;
    wk.x_tmp = p; p += 12288u;
    wk.w_tmp = p;

    rng_state = seed ? seed : 1u;
    for (i = 0; i < m.in_ch * 32u * 32u; i++) {
        wk.x[i] = (int16_t)(rand_gauss_q88() << 3); /* Q4.11 */
    }

    out_rgb = wk.pool + 262144u; /* buf_c (128 KB): never overlaps esr_a/b or vga_present scratch! */
#if DOS_VGA
    vga_init();
#else
    printf("PERSIAN386 v3: generating %dx%d Persian cat (seed=%u, class=%d/%u, %u RF steps, solver=%u, flags=%u)...\n",
           (m.flags_v3 & (1u | 4u)) ? 128 : ((m.in_ch == 12) ? 64 : 32),
           (m.flags_v3 & (1u | 4u)) ? 128 : ((m.in_ch == 12) ? 64 : 32),
           seed, cls_id, m.num_classes, m.rf_steps, m.solver, m.flags_v3);
#endif

    for (s = 0; s < m.rf_steps; s++) {
        v3_rf_step(&m, &wk, s, cls_id);
#if DOS_VGA
        if (m.in_ch == 12) {
            v3_pixel_shuffle_2x(wk.x_tmp, out_rgb, 3, 32, 32);
            vga_present(out_rgb, 64, V3_Q11_ONE, wk.pool);
        } else {
            vga_present(wk.x_tmp, 32, V3_Q11_ONE, wk.pool);
        }
#endif
    }

    if (m.flags_v3 & 4u) {
        /* Phase 1 complete: unpack 64x64 into wk.s1 (24 KB), then FREE Stage-1 weights! */
        int16_t *img64 = wk.s1;
        Stage2ESR s2;
        uint8_t *s2_buf;
        int16_t *s2_extra = NULL, *esr_a, *esr_b;

        v3_pixel_shuffle_2x(wk.x, img64, 3, 32, 32);
        for (i = 0; i < 3u * 64u * 64u; i++) {
            if (img64[i] < -V3_Q11_ONE) img64[i] = -V3_Q11_ONE;
            else if (img64[i] > V3_Q11_ONE) img64[i] = V3_Q11_ONE;
        }
#if DOS_VGA
        vga_present(img64, 64, V3_Q11_ONE, wk.pool);
#endif
        free(bin_buf);
        bin_buf = NULL;

        /* Phase 2: stream Stage-2 64->128 ESRGAN weights from disk */
        s2_buf = (uint8_t *)malloc(stage2_bytes);
        if (!s2_buf || fseek(f, (long)stage1_bytes, SEEK_SET) != 0 ||
            fread(s2_buf, 1, stage2_bytes, f) != stage2_bytes) {
            fprintf(stderr, "Error: failed to stream Stage-2 (%lu bytes)\n", (unsigned long)stage2_bytes);
            free(s2_buf); fclose(f); free(work_mem); return 1;
        }
        fclose(f); f = NULL;
        if (v3_init_stage2(s2_buf, stage2_bytes, &s2) != 0) {
            fprintf(stderr, "Error: invalid Stage-2 payload\n");
            free(s2_buf); free(work_mem); return 1;
        }
        if (s2.c_sr <= 32) {
            esr_a = wk.pool;
            esr_b = wk.pool + 131072u;
        } else {
            size_t plane_el = (size_t)s2.c_sr * 64u * 64u;
            s2_extra = (int16_t *)malloc(2u * plane_el * sizeof(int16_t));
            if (!s2_extra) {
                fprintf(stderr, "Error: out of memory (Stage-2 buffers)\n");
                free(s2_buf); free(work_mem); return 1;
            }
            esr_a = s2_extra;
            esr_b = s2_extra + plane_el;
        }
        v3_run_stage2(&s2, wk.w_tmp, img64, esr_a, esr_b, out_rgb);
        free(s2_extra);
        free(s2_buf);
        out_sz = 128;
    } else {
        out_sz = v3_decode_output(&m, &wk, wk.x, out_rgb);
    }

#if DOS_VGA
    vga_present(out_rgb, out_sz, V3_Q11_ONE, wk.pool);
    getch();
    vga_close();
#endif

    save_bmp(out_path, out_rgb, out_sz, V3_Q11_ONE);
    printf("Saved %s (%dx%d)\n", out_path, out_sz, out_sz);
    free(work_mem);
    free(bin_buf);
    if (f) fclose(f);
    return 0;
}

static int run_v4(const char *weights_path, const char *out_path, uint32_t seed, int cls_id) {
    FILE *f = fopen(weights_path, "rb");
    uint8_t *bin_buf;
    long flen;
    ModelV4 m;
    WorkV4 wk;
    int16_t *work_mem, *out_rgb;
    uint32_t i, s;
    int out_sz;

    if (!f) { fprintf(stderr, "Error: cannot open %s\n", weights_path); return 1; }
    fseek(f, 0, SEEK_END);
    flen = ftell(f);
    fseek(f, 0, SEEK_SET);
    bin_buf = (uint8_t *)malloc((size_t)flen);
    if (!bin_buf || fread(bin_buf, 1, (size_t)flen, f) != (size_t)flen) {
        fprintf(stderr, "Error: failed to read %s (%ld bytes)\n", weights_path, flen);
        free(bin_buf); fclose(f); return 1;
    }
    fclose(f);

    if (v4_init_model(bin_buf, (size_t)flen, &m) != 0) {
        fprintf(stderr, "Error: invalid PERSIAN.BIN v4\n");
        free(bin_buf); return 1;
    }
    if (cls_id < 0 || (uint32_t)cls_id >= m.num_classes) cls_id = 1;

    /* Contiguous 1046 KB work allocation: pool(1024K) + 5*z(10K) + w_tmp(12K) */
    size_t n_work = 524288u + 5u * 1024u + 6144u;
    work_mem = (int16_t *)malloc(n_work * sizeof(int16_t));
    if (!work_mem) {
        fprintf(stderr, "Error: out of memory (v4 work)\n");
        free(bin_buf); return 1;
    }
    int16_t *p = work_mem;
    wk.pool  = p; p += 524288u;
    wk.z     = p; p += 1024u;
    wk.v1    = p; p += 1024u;
    wk.v2    = p; p += 1024u;
    wk.v_u   = p; p += 1024u;
    wk.z_tmp = p; p += 1024u;
    wk.w_tmp = p;

    rng_state = seed ? seed : 1u;
    for (i = 0; i < 4u * 16u * 16u; i++) {
        wk.z[i] = (int16_t)(rand_gauss_q88() << 3); /* Q4.11 */
    }

    out_rgb = wk.pool + 262144u; /* Safe non-overlapping output buffer (256 KB) */
#if DOS_VGA
    vga_init();
#else
    printf("PERSIAN386 v4: generating %dx%d Latent DiT+VAE Persian cat (seed=%u, class=%d/%u, %u RF steps, solver=%u)...\n",
           (m.flags_v4 & 1u) ? 128 : 64, (m.flags_v4 & 1u) ? 128 : 64,
           seed, cls_id, m.num_classes, m.rf_steps, m.solver);
#endif

    for (s = 0; s < m.rf_steps; s++) {
        v4_rf_step(&m, &wk, s, cls_id);
#if DOS_VGA
        /* Decode 64x64 preview every 5 steps (or final) to keep 386 VGA responsive */
        if ((s % 5u) == 0u || s == m.rf_steps - 1u) {
            v4_vae_decode(&m, &wk, wk.z_tmp, out_rgb, 0);
            vga_present(out_rgb, 64, V3_Q11_ONE, wk.pool);
        }
#endif
    }

    out_sz = v4_vae_decode(&m, &wk, wk.z, out_rgb, 1);
#if DOS_VGA
    vga_present(out_rgb, out_sz, V3_Q11_ONE, wk.pool);
    getch();
    vga_close();
#endif

    save_bmp(out_path, out_rgb, out_sz, V3_Q11_ONE);
    printf("Saved %s (%dx%d)\n", out_path, out_sz, out_sz);
    free(work_mem);
    free(bin_buf);
    return 0;
}

static int run_v5(const char *weights_path, const char *out_path, uint32_t seed, int cls_id) {
    FILE *f = fopen(weights_path, "rb");
    uint8_t *bin_buf;
    long flen;
    ModelV5 m;
    WorkV5 wk;
    int16_t *work_mem, *out_rgb;
    uint32_t i;
    int out_sz;

    if (!f) { fprintf(stderr, "Error: cannot open %s\n", weights_path); return 1; }
    fseek(f, 0, SEEK_END);
    flen = ftell(f);
    fseek(f, 0, SEEK_SET);
    bin_buf = (uint8_t *)malloc((size_t)flen);
    if (!bin_buf || fread(bin_buf, 1, (size_t)flen, f) != (size_t)flen) {
        fprintf(stderr, "Error: failed to read %s (%ld bytes)\n", weights_path, flen);
        free(bin_buf); fclose(f); return 1;
    }
    fclose(f);

    if (v5_init_model(bin_buf, (size_t)flen, &m) != 0) {
        fprintf(stderr, "Error: invalid PERSIAN.BIN v5\n");
        free(bin_buf); return 1;
    }
    if (cls_id < 0 || (uint32_t)cls_id >= m.num_classes) cls_id = 1;

    /* Contiguous 1132 KB allocation: pool(1024K) + out_rgb(96K) + z(0.5K) + w_tmp(12K) */
    size_t n_work = 524288u + 49152u + 256u + 6144u;
    work_mem = (int16_t *)malloc(n_work * sizeof(int16_t));
    if (!work_mem) {
        fprintf(stderr, "Error: out of memory (v5 work)\n");
        free(bin_buf); return 1;
    }
    int16_t *p = work_mem;
    wk.pool  = p; p += 524288u;
    out_rgb  = p; p += 49152u;
    wk.z     = p; p += 256u;
    wk.w_tmp = p;

    rng_state = seed ? seed : 1u;
    for (i = 0; i < m.z_dim; i++) wk.z[i] = (int16_t)(rand_gauss_q88() << 3);

#if DOS_VGA
    vga_init();
#else
    printf("PERSIAN386 v5: generating %ux%u Single-Pass R3GAN Persian cat (seed=%u, class=%d/%u)...\n",
           m.out_res, m.out_res, seed, cls_id, m.num_classes);
#endif
    out_sz = v5_generate(&m, &wk, wk.z, cls_id, out_rgb);
#if DOS_VGA
    vga_present(out_rgb, out_sz, V3_Q11_ONE, wk.pool);
    getch();
    vga_close();
#endif
    save_bmp(out_path, out_rgb, out_sz, V3_Q11_ONE);
    printf("Saved %s (%dx%d)\n", out_path, out_sz, out_sz);
    free(work_mem);
    free(bin_buf);
    return 0;
}

static int run_v6(const char *weights_path, const char *out_path, uint32_t seed, int cls_id) {
    FILE *f = fopen(weights_path, "rb");
    uint8_t *bin_buf;
    long flen;
    ModelV6 m;
    WorkV6 wk;
    int16_t *work_mem, *out_rgb;
    uint32_t s;
    int out_sz;

    if (!f) { fprintf(stderr, "Error: cannot open %s\n", weights_path); return 1; }
    fseek(f, 0, SEEK_END);
    flen = ftell(f);
    fseek(f, 0, SEEK_SET);
    bin_buf = (uint8_t *)malloc((size_t)flen);
    if (!bin_buf || fread(bin_buf, 1, (size_t)flen, f) != (size_t)flen) {
        fprintf(stderr, "Error: failed to read %s (%ld bytes)\n", weights_path, flen);
        free(bin_buf); fclose(f); return 1;
    }
    fclose(f);

    if (v6_init_model(bin_buf, (size_t)flen, &m) != 0) {
        fprintf(stderr, "Error: invalid PERSIAN.BIN v6\n");
        free(bin_buf); return 1;
    }
    if (cls_id < 0 || (uint32_t)cls_id >= m.num_classes) cls_id = 1;

    /* Contiguous 1132 KB allocation: pool(1024K) + out_rgb(96K) + w_tmp(12K) */
    size_t n_work = 524288u + 49152u + 6144u;
    work_mem = (int16_t *)malloc(n_work * sizeof(int16_t));
    if (!work_mem) {
        fprintf(stderr, "Error: out of memory (v6 work)\n");
        free(bin_buf); return 1;
    }
    wk.pool  = work_mem;
    out_rgb  = work_mem + 524288u;
    wk.w_tmp = out_rgb + 49152u;

    rng_state = seed ? seed : 1u;
    v6_reset_tokens(&m, &wk);

#if DOS_VGA
    vga_init();
#else
    printf("PERSIAN386 v6: generating %ux%u MaskGIT+VQGAN Persian cat (seed=%u, class=%d/%u, %u steps)...\n",
           m.out_res, m.out_res, seed, cls_id, m.num_classes, m.mask_steps);
#endif
    for (s = 0; s < m.mask_steps; s++) {
        v6_maskgit_step(&m, &wk, s, cls_id, xorshift32);
#if DOS_VGA
        out_sz = v6_vqgan_decode(&m, &wk, wk.preview, out_rgb);
        vga_present(out_rgb, out_sz, V3_Q11_ONE, wk.pool);
#endif
    }
    out_sz = v6_vqgan_decode(&m, &wk, wk.tokens, out_rgb);
#if DOS_VGA
    vga_present(out_rgb, out_sz, V3_Q11_ONE, wk.pool);
    getch();
    vga_close();
#endif
    save_bmp(out_path, out_rgb, out_sz, V3_Q11_ONE);
    printf("Saved %s (%dx%d)\n", out_path, out_sz, out_sz);
    free(work_mem);
    free(bin_buf);
    return 0;
}

int main(int argc, char **argv) {
    Model model;
    uint32_t seed = 42, ver = 0;
    const char *weights_path = "PERSIAN.BIN";
    const char *out_path = "CAT.BMP";
    int cls_id = 1;
    uint32_t i, s;
    FILE *probe;

    if (argc >= 2) seed = (uint32_t)strtoul(argv[1], NULL, 10);
    if (argc >= 3) out_path = argv[2];
    if (argc >= 4) weights_path = argv[3];
    if (argc >= 5) cls_id = parse_class_arg(argv[4]);

    /* Peek version field to dispatch v3/v4/v5/v6 cleanly without allocating v2 buffers */
    probe = fopen(weights_path, "rb");
    if (probe) {
        char magic[8];
        if (fread(magic, 1, 8, probe) == 8 && memcmp(magic, "PCAT386\0", 8) == 0) {
            if (fread(&ver, 4, 1, probe) != 1) ver = 0;
        }
        fclose(probe);
    }
    if (ver == 3) return run_v3(weights_path, out_path, seed, cls_id);
    if (ver == 4) return run_v4(weights_path, out_path, seed, cls_id);
    if (ver == 5) return run_v5(weights_path, out_path, seed, cls_id);
    if (ver == 6) return run_v6(weights_path, out_path, seed, cls_id);

    if (load_model(weights_path, &model) != 0) {
        return 1;
    }
    if (alloc_v2_work(model.flags) != 0) {
        fprintf(stderr, "Error: out of memory (work buffers)\n");
        free_model(&model);
        return 1;
    }

    int q_one = (model.flags & 8u) ? 2048 : Q8_ONE;
    rng_state = seed ? seed : 1u;
    for (i = 0; i < 3 * 32 * 32; i++) {
        int16_t g = rand_gauss_q88();
        buf_x[i] = (model.flags & 8u) ? (int16_t)(g << 3) : g;
    }

#if DOS_VGA
    vga_init();
    vga_present(buf_x, 32, q_one, buf_a);
#else
    printf("PERSIAN386: generating %s Persian cat (seed=%u, %u DDIM steps)...\n",
           (model.flags & (4u | 32u | 64u)) ? "64x64" : "32x32", seed, model.ddim_steps);
#endif

    for (s = 0; s < model.ddim_steps; s++) {
        if (model.cfg_scale_q8 > 256) {
            unet_forward(&model, buf_x, buf_eps_u, (int)s, (int)model.ddim_steps);
            unet_forward(&model, buf_x, buf_eps, (int)s, 0);
            for (i = 0; i < 3 * 32 * 32; i++) {
                int32_t eu = (int32_t)buf_eps_u[i];
                int32_t ec = (int32_t)buf_eps[i];
                int32_t v = eu + (((int32_t)model.cfg_scale_q8 * (ec - eu)) >> 8);
                if (v < -32768) v = -32768;
                else if (v > 32767) v = 32767;
                buf_eps[i] = (int16_t)v;
            }
        } else {
            unet_forward(&model, buf_x, buf_eps, (int)s, 0);
        }
        ddim_step(buf_x, buf_eps, &model.sched[s], (s == model.ddim_steps - 1), q_one);
#if DOS_VGA
        vga_present(buf_x, 32, q_one, buf_a);
#endif
    }

    if (model.flags & (4u | 32u | 64u)) {
        sr_upscale_2x(&model, buf_x, buf_sr_in);
#if DOS_VGA
        vga_present(buf_sr_in, 64, q_one, buf_a);
#endif
        save_bmp(out_path, buf_sr_in, 64, q_one);
    } else {
        save_bmp(out_path, buf_x, 32, q_one);
    }

#if DOS_VGA
    getch();
    vga_close();
#endif

    printf("Saved %s\n", out_path);
    free(v2_pool);
    free_model(&model);
    return 0;
}
