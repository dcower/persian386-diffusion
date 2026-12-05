/*
 * PERSIAN386 v3 Pure-Integer Inference Engine (shared by persian386.c and persian_wasm.c)
 *
 * Features (100% pure integer C99, zero float/double/math.h, zero malloc):
 *   - Native 64x64 via Space-to-Depth (PixelUnshuffle 2x2: 64x64x3 -> 32x32x12)
 *   - Rectified Flow (v = eps - x0) with Euler / AB2 / 2nd-Order Heun + Guidance Interval
 *   - Modern ADM ResBlocks: GroupNorm (exact isqrt64) + SiLU 513-entry LUT + AdaGN + unclamped skip
 *   - 4-Head MHSA (d_attn=128, 4x32, exact single-division softmax) @ 8x8 & 4x4
 *   - Universal Packed ConvV3: fmt=0 (INT8), fmt=1 (INT16 boundary), fmt=2 (NF4-blk36 4.22 bpp)
 *   - Q8.24 per-channel scales (round-to-nearest), Q4.11 activations (1.0 = 2048)
 *   - Optional Stage-2 128x128 Late-PixelShuffle ESRGAN (flags_v3 & 1, 0 extra RAM)
 */

#ifndef PERSIAN_V3_H
#define PERSIAN_V3_H

#include <stdint.h>
#include <stddef.h>

#define V3_MAX_STEPS 64
#define V3_MAX_RES   2
#define V3_Q11_ONE   2048
#define V3_RELU6_MAX (6 * V3_Q11_ONE)

static void *v3_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n--) *d++ = *s++;
    return dst;
}

static uint32_t v3_read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Exact 64-bit integer floor square root */
static uint32_t v3_isqrt64(uint64_t n) {
    uint64_t x = n, r = 0, bit = (uint64_t)1 << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0) {
        if (x >= r + bit) {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return (uint32_t)r;
}

/* Standard QLoRA NF4 codebook in Q0.12 (round(nf4 * 4096)) */
static const int16_t V3_NF4_Q12[16] = {
    -4096, -2852, -2151, -1617, -1165,  -757,  -373,     0,
      326,   659,  1008,  1384,  1805,  2305,  2961,  4096
};

/* 256-entry exp(-k/32) LUT in Q0.8 */
static const uint16_t V3_EXP_LUT[256] = {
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

/* 513-entry SiLU LUT covering [-8.0, +8.0] in Q4.11 (step = 1/32 = 64 LSB) */
static const int16_t V3_SILU_LUT[513] = {
       -5,    -6,    -6,    -6,    -6,    -6,    -6,    -7,    -7,    -7,    -7,    -7,    -8,    -8,    -8,    -8,
       -8,    -9,    -9,    -9,    -9,   -10,   -10,   -10,   -11,   -11,   -11,   -11,   -12,   -12,   -12,   -13,
      -13,   -13,   -14,   -14,   -15,   -15,   -15,   -16,   -16,   -17,   -17,   -18,   -18,   -18,   -19,   -19,
      -20,   -21,   -21,   -22,   -22,   -23,   -23,   -24,   -25,   -25,   -26,   -27,   -27,   -28,   -29,   -30,
      -30,   -31,   -32,   -33,   -34,   -35,   -35,   -36,   -37,   -38,   -39,   -40,   -41,   -42,   -44,   -45,
      -46,   -47,   -48,   -49,   -51,   -52,   -53,   -55,   -56,   -58,   -59,   -61,   -62,   -64,   -65,   -67,
      -69,   -70,   -72,   -74,   -76,   -78,   -79,   -81,   -83,   -86,   -88,   -90,   -92,   -94,   -97,   -99,
     -101,  -104,  -106,  -109,  -111,  -114,  -117,  -120,  -122,  -125,  -128,  -131,  -134,  -138,  -141,  -144,
     -147,  -151,  -154,  -158,  -161,  -165,  -169,  -173,  -176,  -180,  -184,  -189,  -193,  -197,  -201,  -206,
     -210,  -215,  -219,  -224,  -229,  -234,  -238,  -243,  -248,  -254,  -259,  -264,  -269,  -275,  -280,  -286,
     -291,  -297,  -303,  -309,  -314,  -320,  -326,  -332,  -338,  -345,  -351,  -357,  -363,  -369,  -376,  -382,
     -388,  -395,  -401,  -408,  -414,  -420,  -427,  -433,  -439,  -446,  -452,  -458,  -464,  -470,  -476,  -482,
     -488,  -494,  -500,  -505,  -511,  -516,  -521,  -526,  -531,  -535,  -539,  -544,  -548,  -551,  -555,  -558,
     -560,  -563,  -565,  -567,  -568,  -569,  -570,  -570,  -570,  -569,  -568,  -567,  -565,  -562,  -559,  -555,
     -551,  -546,  -540,  -534,  -527,  -520,  -511,  -502,  -493,  -482,  -471,  -459,  -446,  -433,  -418,  -403,
     -387,  -370,  -352,  -333,  -313,  -292,  -270,  -248,  -224,  -200,  -174,  -148,  -120,   -92,   -62,   -32,
        0,    32,    66,   100,   136,   172,   210,   248,   288,   328,   370,   412,   455,   499,   544,   590,
      637,   685,   734,   783,   834,   885,   937,   990,  1043,  1098,  1153,  1208,  1265,  1322,  1380,  1438,
     1497,  1557,  1617,  1678,  1739,  1801,  1864,  1927,  1990,  2054,  2118,  2183,  2248,  2313,  2379,  2445,
     2512,  2578,  2645,  2713,  2780,  2848,  2917,  2985,  3053,  3122,  3191,  3260,  3329,  3399,  3468,  3538,
     3608,  3678,  3748,  3818,  3888,  3958,  4028,  4098,  4169,  4239,  4309,  4380,  4450,  4520,  4591,  4661,
     4732,  4802,  4872,  4943,  5013,  5083,  5153,  5223,  5294,  5364,  5434,  5504,  5574,  5643,  5713,  5783,
     5853,  5922,  5992,  6061,  6131,  6200,  6269,  6338,  6408,  6477,  6546,  6614,  6683,  6752,  6821,  6889,
     6958,  7026,  7095,  7163,  7231,  7299,  7368,  7436,  7504,  7571,  7639,  7707,  7775,  7842,  7910,  7977,
     8045,  8112,  8179,  8246,  8314,  8381,  8448,  8515,  8582,  8648,  8715,  8782,  8849,  8915,  8982,  9048,
     9115,  9181,  9247,  9314,  9380,  9446,  9512,  9578,  9645,  9711,  9777,  9842,  9908,  9974, 10040, 10106,
    10171, 10237, 10303, 10368, 10434, 10499, 10565, 10630, 10696, 10761, 10827, 10892, 10957, 11023, 11088, 11153,
    11218, 11283, 11348, 11414, 11479, 11544, 11609, 11674, 11739, 11804, 11869, 11933, 11998, 12063, 12128, 12193,
    12258, 12322, 12387, 12452, 12517, 12581, 12646, 12711, 12775, 12840, 12905, 12969, 13034, 13098, 13163, 13227,
    13292, 13357, 13421, 13486, 13550, 13614, 13679, 13743, 13808, 13872, 13937, 14001, 14065, 14130, 14194, 14259,
    14323, 14387, 14452, 14516, 14580, 14645, 14709, 14773, 14837, 14902, 14966, 15030, 15095, 15159, 15223, 15287,
    15352, 15416, 15480, 15544, 15608, 15673, 15737, 15801, 15865, 15929, 15994, 16058, 16122, 16186, 16250, 16314,
    16379
};

static int16_t v3_silu_q11(int32_t x) {
    if (x <= -16384) return 0;
    if (x >= 16384) return (x > 32767) ? 32767 : (int16_t)x;
    int32_t u = x + 16384;
    int32_t idx = u >> 6;
    int32_t frac = u & 63;
    int32_t v0 = V3_SILU_LUT[idx];
    int32_t v1 = V3_SILU_LUT[idx + 1];
    return (int16_t)(v0 + (((v1 - v0) * frac + 32) >> 6));
}

typedef struct {
    uint32_t c;
    const int16_t *gamma; /* [c] Q4.11 */
    const int16_t *beta;  /* [c] Q4.11 */
} GNV3;

typedef struct {
    uint32_t in_c;
    uint32_t out_c;
    uint32_t k;     /* 1 or 3 */
    uint32_t fmt;   /* 0=INT8, 1=INT16, 2=NF4-blk36 */
    const int32_t *scale_q24; /* [out_c] */
    const int8_t  *w_i8;      /* fmt==0 */
    const int16_t *w_i16;     /* fmt==1 */
    const uint8_t *blk_scale; /* fmt==2: [out_c * (in_c/4)] */
    const uint8_t *nibbles;   /* fmt==2: [out_c * (in_c/4) * 18] */
    const int32_t *bias_q11;  /* [out_c] */
} ConvV3;

typedef struct {
    GNV3   gn1;
    ConvV3 conv1;
    GNV3   gn2;
    ConvV3 ada_proj; /* 1x1: 128 -> 2*out_c */
    ConvV3 conv2;
    int    has_skip;
    ConvV3 skip_conv; /* 1x1: in_c -> out_c */
} ResBlockV3;

typedef struct {
    GNV3   pre_gn;
    ConvV3 qkv_proj; /* 1x1: C -> 384 (4 heads x 32 x 3) */
    ConvV3 o_proj;   /* 1x1: 128 -> C */
} MHSAV3;

typedef struct {
    uint32_t n_res;
    uint32_t c_sr;
    ConvV3   in_conv;     /* 3 -> c_sr */
    ConvV3   res[12];     /* n_res x (c_sr -> c_sr, scaled >> 2 + ReLU6) */
    ConvV3   up_conv;     /* c_sr -> 12 -> PixelShuffle 2x -> 128x128x3 */
} Stage2ESR;

typedef struct ModelV3 {
    uint32_t rf_steps;
    uint32_t solver;       /* 0=Euler, 1=AB2, 2=Heun */
    uint32_t in_ch;        /* 12 for 64x64 S2D, 3 for 32x32 */
    uint32_t ch[4];        /* e.g. 64, 128, 224, 352 */
    uint32_t num_res;      /* 1 or 2 */
    uint32_t gn_groups;    /* 8 or 16 */
    uint32_t attn_mask;    /* bitmask over levels 0..3 */
    uint32_t cfg_scale_q8;
    uint32_t cfg_tmin_q16;
    uint32_t cfg_tmax_q16;
    uint32_t flags_v3;     /* bit0=esr128, bit1=autoguidance, bit2=stage2_stream */
    uint32_t num_classes;  /* header[15]: 0->3 (compat), or 8 (coat colors 3..7) */
    uint32_t stage1_bytes; /* flags_v3 & 4: file offset of Stage-2 blob */
    uint32_t stage2_bytes; /* flags_v3 & 4: byte length of Stage-2 blob */

    uint32_t t_q16[V3_MAX_STEPS + 1];
    const int16_t *t_sin_q11;     /* [(rf_steps+1)*64] */
    ConvV3 t_fc1;                 /* 64 -> 128 */
    ConvV3 t_fc2;                 /* 128 -> 128 */
    const int16_t *class_emb_q11; /* [num_classes*128] */

    ConvV3     in_conv;
    ResBlockV3 enc_res[3][V3_MAX_RES];
    MHSAV3     enc_attn[3];
    ResBlockV3 bot_res[2];
    MHSAV3     bot_attn;
    ResBlockV3 dec_res[3][V3_MAX_RES];
    MHSAV3     dec_attn[3];
    GNV3       out_gn;
    ConvV3     out_conv;
    ConvV3     esr128[5]; /* flags_v3 & 1: 3->32, 3x 32->32 res>>2, 32->12 */
    struct ModelV3 *bad_model; /* flags_v3 & 2: tiny Autoguidance companion */
} ModelV3;

/* Workspace pointers (zero static allocation inside header; caller provides ~980 KB total) */
typedef struct {
    int16_t *pool;    /* 640 KB = 327680 int16: buf_a(384K) + buf_b(128K) + buf_c(128K) */
    int16_t *s1;      /* 128 KB: 64*32*32 */
    int16_t *s2;      /*  64 KB: 128*16*16 */
    int16_t *s3;      /*  28 KB: 224*8*8 */
    int16_t *x;       /*  24 KB: 12*32*32 */
    int16_t *v1;      /*  24 KB: 12*32*32 */
    int16_t *v2;      /*  24 KB: 12*32*32 (Heun v2 / AB2 v_prev) */
    int16_t *v_u;     /*  24 KB: 12*32*32 (CFG uncond scratch, never aliases pool!) */
    int16_t *x_tmp;   /*  24 KB: 12*32*32 (Heun predictor / x0 preview) */
    int16_t *w_tmp;   /*  12 KB: 6144 int16 for NF4 unpack of one output channel */
} WorkV3;

/* ---- Binary Parser (zero-copy pointers into byte buffer) ---- */
static int v3_parse_gn(const uint8_t **pp, const uint8_t *end, uint32_t c, GNV3 *g) {
    size_t bytes = (size_t)c * 2;
    if (*pp + bytes * 2 > end) return -1;
    g->c = c;
    g->gamma = (const int16_t *)(*pp); *pp += bytes;
    g->beta  = (const int16_t *)(*pp); *pp += bytes;
    return 0;
}

static int v3_parse_conv(const uint8_t **pp, const uint8_t *end, ConvV3 *cv) {
    if (*pp + 16 > end) return -1;
    cv->in_c  = v3_read_u32(*pp); *pp += 4;
    cv->out_c = v3_read_u32(*pp); *pp += 4;
    cv->k     = v3_read_u32(*pp); *pp += 4;
    cv->fmt   = v3_read_u32(*pp); *pp += 4;

    size_t s_bytes = (size_t)cv->out_c * 4;
    if (*pp + s_bytes > end) return -1;
    cv->scale_q24 = (const int32_t *)(*pp); *pp += s_bytes;
    cv->w_i8 = NULL; cv->w_i16 = NULL; cv->blk_scale = NULL; cv->nibbles = NULL;

    if (cv->fmt == 0) {
        size_t w_bytes = (size_t)cv->out_c * cv->in_c * cv->k * cv->k;
        if (*pp + w_bytes > end) return -1;
        cv->w_i8 = (const int8_t *)(*pp); *pp += w_bytes;
    } else if (cv->fmt == 1) {
        size_t w_bytes = (size_t)cv->out_c * cv->in_c * cv->k * cv->k * 2;
        if (*pp + w_bytes > end) return -1;
        cv->w_i16 = (const int16_t *)(*pp); *pp += w_bytes;
    } else if (cv->fmt == 2) {
        if (cv->k != 3 || (cv->in_c & 3u) != 0) return -1;
        size_t n_blk = (size_t)cv->out_c * (cv->in_c >> 2);
        size_t nib_bytes = n_blk * 18;
        if (*pp + n_blk + nib_bytes > end) return -1;
        cv->blk_scale = *pp; *pp += n_blk;
        cv->nibbles   = *pp; *pp += nib_bytes;
    } else {
        return -1;
    }

    size_t b_bytes = (size_t)cv->out_c * 4;
    if (*pp + b_bytes > end) return -1;
    cv->bias_q11 = (const int32_t *)(*pp); *pp += b_bytes;
    return 0;
}

static int v3_parse_resblock(const uint8_t **pp, const uint8_t *end, uint32_t in_c, uint32_t out_c, ResBlockV3 *rb) {
    if (v3_parse_gn(pp, end, in_c, &rb->gn1) != 0) return -1;
    if (v3_parse_conv(pp, end, &rb->conv1) != 0) return -1;
    if (v3_parse_gn(pp, end, out_c, &rb->gn2) != 0) return -1;
    if (v3_parse_conv(pp, end, &rb->ada_proj) != 0) return -1;
    if (v3_parse_conv(pp, end, &rb->conv2) != 0) return -1;
    rb->has_skip = (in_c != out_c) ? 1 : 0;
    if (rb->has_skip) {
        if (v3_parse_conv(pp, end, &rb->skip_conv) != 0) return -1;
    }
    return 0;
}

static int v3_parse_mhsa(const uint8_t **pp, const uint8_t *end, uint32_t c, MHSAV3 *mh) {
    if (v3_parse_gn(pp, end, c, &mh->pre_gn) != 0) return -1;
    if (v3_parse_conv(pp, end, &mh->qkv_proj) != 0) return -1;
    if (v3_parse_conv(pp, end, &mh->o_proj) != 0) return -1;
    return 0;
}

static int v3_parse_unet_body(const uint8_t **pp, const uint8_t *end, ModelV3 *m) {
    if (v3_parse_conv(pp, end, &m->t_fc1) != 0) return -5;
    if (v3_parse_conv(pp, end, &m->t_fc2) != 0) return -6;
    if (*pp + (size_t)m->num_classes * 128 * 2 > end) return -7;
    m->class_emb_q11 = (const int16_t *)(*pp); *pp += (size_t)m->num_classes * 128 * 2;

    if (v3_parse_conv(pp, end, &m->in_conv) != 0) return -8;

    for (uint32_t lvl = 0; lvl < 3; lvl++) {
        for (uint32_t r = 0; r < m->num_res; r++) {
            uint32_t ic = (r == 0 && lvl > 0) ? m->ch[lvl - 1] : m->ch[lvl];
            if (v3_parse_resblock(pp, end, ic, m->ch[lvl], &m->enc_res[lvl][r]) != 0) return -10;
        }
        if (m->attn_mask & (1u << lvl)) {
            if (v3_parse_mhsa(pp, end, m->ch[lvl], &m->enc_attn[lvl]) != 0) return -11;
        }
    }

    if (v3_parse_resblock(pp, end, m->ch[2], m->ch[3], &m->bot_res[0]) != 0) return -12;
    if (m->attn_mask & (1u << 3)) {
        if (v3_parse_mhsa(pp, end, m->ch[3], &m->bot_attn) != 0) return -13;
    }
    if (v3_parse_resblock(pp, end, m->ch[3], m->ch[3], &m->bot_res[1]) != 0) return -14;

    for (int lvl = 2; lvl >= 0; lvl--) {
        for (uint32_t r = 0; r < m->num_res; r++) {
            uint32_t ic = (r == 0) ? (m->ch[lvl + 1] + m->ch[lvl]) : m->ch[lvl];
            if (v3_parse_resblock(pp, end, ic, m->ch[lvl], &m->dec_res[lvl][r]) != 0) return -15;
        }
        if (m->attn_mask & (1u << lvl)) {
            if (v3_parse_mhsa(pp, end, m->ch[lvl], &m->dec_attn[lvl]) != 0) return -16;
        }
    }

    if (v3_parse_gn(pp, end, m->ch[0], &m->out_gn) != 0) return -17;
    if (v3_parse_conv(pp, end, &m->out_conv) != 0) return -18;
    return 0;
}

static int v3_init_model_ex(const uint8_t *buf, size_t len, ModelV3 *m, ModelV3 *bad_slot) {
    if (len < 72) return -1;
    const uint8_t *p = buf + 8; /* skip magic */
    const uint8_t *end = buf + len;

    uint32_t ver = v3_read_u32(p); p += 4;
    if (ver != 3) return -2;
    m->rf_steps     = v3_read_u32(p); p += 4;
    m->solver       = v3_read_u32(p); p += 4;
    m->in_ch        = v3_read_u32(p); p += 4;
    m->ch[0]        = v3_read_u32(p); p += 4;
    m->ch[1]        = v3_read_u32(p); p += 4;
    m->ch[2]        = v3_read_u32(p); p += 4;
    m->ch[3]        = v3_read_u32(p); p += 4;
    m->num_res      = v3_read_u32(p); p += 4;
    m->gn_groups    = v3_read_u32(p); p += 4;
    m->attn_mask    = v3_read_u32(p); p += 4;
    m->cfg_scale_q8 = v3_read_u32(p); p += 4;
    m->cfg_tmin_q16 = v3_read_u32(p); p += 4;
    m->cfg_tmax_q16 = v3_read_u32(p); p += 4;
    m->flags_v3     = v3_read_u32(p); p += 4;
    m->num_classes  = v3_read_u32(p); p += 4;
    if (m->num_classes == 0) m->num_classes = 3;
    m->stage1_bytes = 0;
    m->stage2_bytes = 0;
    m->bad_model    = NULL;

    if (m->flags_v3 & 4u) {
        if (p + 8 > end) return -3;
        m->stage1_bytes = v3_read_u32(p); p += 4;
        m->stage2_bytes = v3_read_u32(p); p += 4;
    }

    if (m->rf_steps == 0 || m->rf_steps > V3_MAX_STEPS ||
        m->num_res == 0 || m->num_res > V3_MAX_RES ||
        m->num_classes < 3 || m->num_classes > 32 ||
        (m->in_ch != 3 && m->in_ch != 12) ||
        m->ch[0] > 64 || m->ch[1] > 128 || m->ch[2] > 224 || m->ch[3] > 352) {
        return -3;
    }

    size_t t_cnt = (size_t)(m->rf_steps + 1);
    if (p + t_cnt * 4 + t_cnt * 64 * 2 > end) return -4;
    for (size_t i = 0; i < t_cnt; i++) { m->t_q16[i] = v3_read_u32(p); p += 4; }
    m->t_sin_q11 = (const int16_t *)p; p += t_cnt * 64 * 2;

    int rc = v3_parse_unet_body(&p, end, m);
    if (rc != 0) return rc;

    if (m->flags_v3 & 1u) {
        for (int i = 0; i < 5; i++) {
            if (v3_parse_conv(&p, end, &m->esr128[i]) != 0) return -19;
        }
    }
    if (m->flags_v3 & 2u) {
        if (!bad_slot || p + 4 > end) return -20;
        uint32_t bad_len = v3_read_u32(p); p += 4;
        if (p + bad_len > end) return -21;
        if (v3_init_model_ex(p, bad_len, bad_slot, NULL) != 0) return -22;
        m->bad_model = bad_slot;
        p += bad_len;
    }
    return 0;
}

static inline int v3_init_model(const uint8_t *buf, size_t len, ModelV3 *m) {
    return v3_init_model_ex(buf, len, m, NULL);
}

static int v3_init_stage2(const uint8_t *buf, size_t len, Stage2ESR *s2) {
    if (len < 8) return -1;
    const uint8_t *p = buf, *end = buf + len;
    s2->n_res = v3_read_u32(p); p += 4;
    s2->c_sr  = v3_read_u32(p); p += 4;
    if (s2->n_res > 12 || s2->c_sr == 0 || s2->c_sr > 64) return -2;
    if (v3_parse_conv(&p, end, &s2->in_conv) != 0) return -3;
    for (uint32_t i = 0; i < s2->n_res; i++) {
        if (v3_parse_conv(&p, end, &s2->res[i]) != 0) return -4;
    }
    if (v3_parse_conv(&p, end, &s2->up_conv) != 0) return -5;
    return 0;
}

/* ---- Pure-Integer Kernels ---- */
static void v3_groupnorm_inplace(int16_t *x, int C, int hw, int G, const GNV3 *gn) {
    int c_per_g = C / G;
    int n_elem = c_per_g * hw;
    for (int g = 0; g < G; g++) {
        int c0 = g * c_per_g;
        int64_t sum = 0;
        for (int c = 0; c < c_per_g; c++) {
            const int16_t *ch = x + (c0 + c) * hw;
            for (int i = 0; i < hw; i++) sum += ch[i];
        }
        int32_t mean = (int32_t)(sum / n_elem);
        uint64_t var_sum = 0;
        for (int c = 0; c < c_per_g; c++) {
            const int16_t *ch = x + (c0 + c) * hw;
            for (int i = 0; i < hw; i++) {
                int64_t d = (int64_t)ch[i] - mean;
                var_sum += (uint64_t)(d * d);
            }
        }
        uint64_t var_q22 = var_sum / (uint64_t)n_elem;
        /* Shift << 12 -> Q34 before isqrt64 for <0.01% precision on small std */
        uint32_t std_q17 = v3_isqrt64((var_q22 + 42u) << 12);
        if (std_q17 == 0) std_q17 = 1;
        uint32_t inv_std_q16 = (uint32_t)(((uint64_t)1 << 33) / std_q17);
        for (int c = 0; c < c_per_g; c++) {
            int ci = c0 + c;
            int16_t *ch = x + ci * hw;
            int64_t mult_q16 = ((int64_t)inv_std_q16 * (int64_t)gn->gamma[ci] + 1024) >> 11;
            int32_t beta = (int32_t)gn->beta[ci];
            for (int i = 0; i < hw; i++) {
                int64_t v = (((int64_t)((int32_t)ch[i] - mean) * mult_q16 + 32768) >> 16) + beta;
                if (v < -32768) v = -32768;
                else if (v > 32767) v = 32767;
                ch[i] = (int16_t)v;
            }
        }
    }
}

static void v3_silu_inplace(int16_t *x, int n) {
    for (int i = 0; i < n; i++) x[i] = v3_silu_q11(x[i]);
}

/* Universal Packed ConvV3 (k=1 or k=3; fmt=0 INT8, fmt=1 INT16, fmt=2 NF4-blk36) */
static void v3_conv(
    const int16_t *in, int16_t *out, int H, int W,
    const ConvV3 *l, int16_t *w_tmp, int post_mode /* 0=none, 1=relu6, 2=res_shr2+relu6 */
) {
    int in_c = (int)l->in_c, out_c = (int)l->out_c, hw = H * W;

    if (l->k == 1) {
        for (int oc = 0; oc < out_c; oc++) {
            int64_t scale = (int64_t)l->scale_q24[oc];
            int32_t bias  = l->bias_q11[oc];
            int16_t *out_oc = out + oc * hw;
            if (l->fmt == 0) {
                const int8_t *w_oc = l->w_i8 + (size_t)oc * in_c;
                for (int i = 0; i < hw; i++) {
                    int64_t acc = 0;
                    for (int ic = 0; ic < in_c; ic++) acc += (int32_t)in[ic * hw + i] * (int32_t)w_oc[ic];
                    int64_t val = ((acc * scale + (1LL << 23)) >> 24) + bias;
                    if (val < -32768) val = -32768; else if (val > 32767) val = 32767;
                    out_oc[i] = (int16_t)val;
                }
            } else {
                const int16_t *w_oc = l->w_i16 + (size_t)oc * in_c;
                for (int i = 0; i < hw; i++) {
                    int64_t acc = 0;
                    for (int ic = 0; ic < in_c; ic++) acc += (int64_t)in[ic * hw + i] * (int64_t)w_oc[ic];
                    int64_t val = ((acc * scale + (1LL << 23)) >> 24) + bias;
                    if (val < -32768) val = -32768; else if (val > 32767) val = 32767;
                    out_oc[i] = (int16_t)val;
                }
            }
        }
        return;
    }

    /* k == 3 */
    for (int oc = 0; oc < out_c; oc++) {
        int64_t scale = (int64_t)l->scale_q24[oc];
        int32_t bias  = l->bias_q11[oc];
        int16_t *out_oc = out + oc * hw;
        const int16_t *res_oc = (post_mode == 2) ? (in + oc * hw) : NULL;
        int rshift = 24;

        const int8_t  *w8  = NULL;
        const int16_t *w16 = NULL;
        if (l->fmt == 0) {
            w8 = l->w_i8 + (size_t)oc * in_c * 9;
        } else if (l->fmt == 1) {
            w16 = l->w_i16 + (size_t)oc * in_c * 9;
        } else {
            /* Unpack NF4-blk36 for this output channel into w_tmp[in_c * 9] (>> 8 -> [-4080, 4080], final >> 28) */
            int n_blk = in_c >> 2;
            const uint8_t *bs  = l->blk_scale + (size_t)oc * n_blk;
            const uint8_t *nib = l->nibbles   + (size_t)oc * n_blk * 18;
            for (int b = 0; b < n_blk; b++) {
                int32_t sc = (int32_t)bs[b];
                int16_t *dst = w_tmp + b * 36;
                const uint8_t *nb = nib + b * 18;
                for (int j = 0; j < 18; j++) {
                    uint8_t byte = nb[j];
                    dst[j * 2]     = (int16_t)(((int32_t)V3_NF4_Q12[byte & 0x0Fu] * sc + 128) >> 8);
                    dst[j * 2 + 1] = (int16_t)(((int32_t)V3_NF4_Q12[byte >> 4]    * sc + 128) >> 8);
                }
            }
            w16 = w_tmp;
            rshift = 28;
        }

        int64_t rhalf = (int64_t)1 << (rshift - 1);

        for (int y = 0; y < H; y++) {
            int interior_y = (y > 0 && y < H - 1);
            for (int x = 0; x < W; x++) {
                int64_t acc = 0;
                if (interior_y && x > 0 && x < W - 1) {
                    int c_off = y * W + x;
                    if (w8) {
                        for (int ic = 0; ic < in_c; ic++) {
                            const int16_t *p = in + ic * hw + c_off;
                            const int8_t  *w = w8 + ic * 9;
                            int32_t s = (int32_t)p[-W - 1] * w[0] + (int32_t)p[-W] * w[1] + (int32_t)p[-W + 1] * w[2]
                                      + (int32_t)p[-1]     * w[3] + (int32_t)p[0]  * w[4] + (int32_t)p[1]      * w[5]
                                      + (int32_t)p[W - 1]  * w[6] + (int32_t)p[W]  * w[7] + (int32_t)p[W + 1]  * w[8];
                            acc += s;
                        }
                    } else {
                        for (int ic = 0; ic < in_c; ic++) {
                            const int16_t *p = in + ic * hw + c_off;
                            const int16_t *w = w16 + ic * 9;
                            if (l->fmt == 2) {
                                /* |w| <= 4080, 9 taps fit safely in int32_t */
                                int32_t s = (int32_t)p[-W - 1] * w[0] + (int32_t)p[-W] * w[1] + (int32_t)p[-W + 1] * w[2]
                                          + (int32_t)p[-1]     * w[3] + (int32_t)p[0]  * w[4] + (int32_t)p[1]      * w[5]
                                          + (int32_t)p[W - 1]  * w[6] + (int32_t)p[W]  * w[7] + (int32_t)p[W + 1]  * w[8];
                                acc += s;
                            } else {
                                acc += (int64_t)p[-W - 1] * w[0] + (int64_t)p[-W] * w[1] + (int64_t)p[-W + 1] * w[2]
                                     + (int64_t)p[-1]     * w[3] + (int64_t)p[0]  * w[4] + (int64_t)p[1]      * w[5]
                                     + (int64_t)p[W - 1]  * w[6] + (int64_t)p[W]  * w[7] + (int64_t)p[W + 1]  * w[8];
                            }
                        }
                    }
                } else {
                    for (int ic = 0; ic < in_c; ic++) {
                        const int16_t *in_ic = in + ic * hw;
                        for (int ky = -1; ky <= 1; ky++) {
                            int iy = y + ky;
                            if ((unsigned)iy < (unsigned)H) {
                                int row_off = iy * W;
                                for (int kx = -1; kx <= 1; kx++) {
                                    int ix = x + kx;
                                    if ((unsigned)ix < (unsigned)W) {
                                        int32_t wt = w8 ? (int32_t)w8[ic * 9 + (ky + 1) * 3 + (kx + 1)]
                                                        : (int32_t)w16[ic * 9 + (ky + 1) * 3 + (kx + 1)];
                                        acc += (int64_t)in_ic[row_off + ix] * (int64_t)wt;
                                    }
                                }
                            }
                        }
                    }
                }
                int64_t val = ((acc * scale + rhalf) >> rshift) + bias;
                if (res_oc) val = (val >> 2) + (int64_t)res_oc[y * W + x];
                if (post_mode >= 1) {
                    if (val < 0) val = 0;
                    else if (val > V3_RELU6_MAX) val = V3_RELU6_MAX;
                } else {
                    if (val < -32768) val = -32768;
                    else if (val > 32767) val = 32767;
                }
                out_oc[y * W + x] = (int16_t)val;
            }
        }
    }
}

static void v3_avgpool2x2(const int16_t *in, int16_t *out, int C, int H, int W) {
    int H2 = H >> 1, W2 = W >> 1, hw = H * W, hw2 = H2 * W2;
    for (int c = 0; c < C; c++) {
        const int16_t *src = in + c * hw;
        int16_t *dst = out + c * hw2;
        for (int y = 0; y < H2; y++) {
            int sy = y << 1;
            for (int x = 0; x < W2; x++) {
                int sx = x << 1;
                int32_t s = (int32_t)src[sy * W + sx] + (int32_t)src[sy * W + sx + 1]
                          + (int32_t)src[(sy + 1) * W + sx] + (int32_t)src[(sy + 1) * W + sx + 1] + 2;
                dst[y * W2 + x] = (int16_t)(s >> 2);
            }
        }
    }
}

static void v3_upsample2x_bilinear(const int16_t *in, int16_t *out, int C, int H, int W) {
    int H2 = H << 1, W2 = W << 1, hw = H * W, hw2 = H2 * W2;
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

static void v3_pixel_shuffle_2x(const int16_t *in, int16_t *out, int out_c, int H, int W) {
    int H2 = H << 1, W2 = W << 1, hw = H * W, hw2 = H2 * W2;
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

/* ADM ResBlock: input in buf_a (in_c@HxW), output in buf_a (out_c@HxW)
 * Uses buf_b (<=128KB) and buf_c (<=128KB). */
static void v3_resblock_inplace(
    int16_t *buf_a, int16_t *buf_b, int16_t *buf_c,
    int H, int W, int G, const ResBlockV3 *rb, const int16_t *t_silu, int16_t *w_tmp
) {
    int in_c = (int)rb->conv1.in_c, out_c = (int)rb->conv1.out_c, hw = H * W;
    int16_t ada[704]; /* 2 * max_out_c (2 * 352 = 704) */

    /* 1. Compute skip branch FIRST into buf_c (<=128 KB) so buf_a can be modified in-place */
    if (rb->has_skip) {
        v3_conv(buf_a, buf_c, H, W, &rb->skip_conv, w_tmp, 0);
    } else {
        v3_memcpy(buf_c, buf_a, (size_t)out_c * hw * sizeof(int16_t));
    }

    /* 2. h = conv1(SiLU(gn1(x))) -> buf_b */
    v3_groupnorm_inplace(buf_a, in_c, hw, G, &rb->gn1);
    v3_silu_inplace(buf_a, in_c * hw);
    v3_conv(buf_a, buf_b, H, W, &rb->conv1, w_tmp, 0);

    /* 3. gn2 + AdaGN(scale, shift) + SiLU in-place on buf_b */
    v3_groupnorm_inplace(buf_b, out_c, hw, G, &rb->gn2);
    v3_conv(t_silu, ada, 1, 1, &rb->ada_proj, w_tmp, 0);
    for (int c = 0; c < out_c; c++) {
        int32_t scale = V3_Q11_ONE + (int32_t)ada[c];
        int32_t shift = (int32_t)ada[out_c + c];
        int16_t *ch = buf_b + c * hw;
        for (int i = 0; i < hw; i++) {
            int32_t v = (int32_t)(((int64_t)scale * (int64_t)ch[i] + 1024) >> 11) + shift;
            if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
            ch[i] = v3_silu_q11(v);
        }
    }

    /* 4. h = conv2(h) -> buf_a, then unclamped residual buf_a += buf_c */
    v3_conv(buf_b, buf_a, H, W, &rb->conv2, w_tmp, 0);
    int n_out = out_c * hw;
    for (int i = 0; i < n_out; i++) {
        int32_t v = (int32_t)buf_a[i] + (int32_t)buf_c[i];
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        buf_a[i] = (int16_t)v;
    }
}

/* 4-Head MHSA (d_attn=128, 4x32, exact single-division softmax), in-place on buf_a.
 * Uses buf_b (qkv: 48KB + h: 28KB) and buf_c (ctx: 16KB + tmp_out: 28KB) -> 0 extra RAM! */
static void v3_mhsa_inplace(
    int16_t *buf_a, int16_t *buf_b, int16_t *buf_c,
    int C, int N, int G, const MHSAV3 *mh, int16_t *w_tmp
) {
    int16_t *h_buf   = buf_c;                 /* C*N <= 224*64 = 14336 int16 (28 KB) */
    int16_t *qkv_buf = buf_b;                 /* 384*N <= 24576 int16 (48 KB) */
    int16_t *ctx_buf = buf_b + 384 * N;       /* 128*N <= 8192 int16 (16 KB); 48+16=64KB <= 128KB */

    v3_memcpy(h_buf, buf_a, (size_t)C * N * sizeof(int16_t));
    v3_groupnorm_inplace(h_buf, C, N, G, &mh->pre_gn);
    v3_conv(h_buf, qkv_buf, 1, N, &mh->qkv_proj, w_tmp, 0);

    const int16_t *Q = qkv_buf;
    const int16_t *K = qkv_buf + 128 * N;
    const int16_t *V = qkv_buf + 256 * N;

    for (int hd = 0; hd < 4; hd++) {
        int c0 = hd * 32;
        for (int i = 0; i < N; i++) {
            int32_t scores[64], w[64];
            int32_t max_s = -2147483647, sum_w = 0;
            for (int j = 0; j < N; j++) {
                int64_t dot = 0;
                for (int d = 0; d < 32; d++) {
                    dot += (int64_t)Q[(c0 + d) * N + i] * (int64_t)K[(c0 + d) * N + j];
                }
                /* 1/sqrt(32) in Q4.11: dot (Q22) * 11585 >> 27 */
                scores[j] = (int32_t)((dot * 11585LL) >> 27);
                if (scores[j] > max_s) max_s = scores[j];
            }
            for (int j = 0; j < N; j++) {
                int32_t diff = (max_s - scores[j]) >> 6;
                w[j] = (diff >= 256) ? 0 : (int32_t)V3_EXP_LUT[diff];
                sum_w += w[j];
            }
            if (sum_w <= 0) sum_w = 1;
            for (int d = 0; d < 32; d++) {
                int32_t acc = 0;
                const int16_t *vd = V + (c0 + d) * N;
                for (int j = 0; j < N; j++) acc += w[j] * (int32_t)vd[j];
                int32_t val = (acc >= 0) ? ((acc + (sum_w >> 1)) / sum_w)
                                         : ((acc - (sum_w >> 1)) / sum_w);
                if (val < -32768) val = -32768; else if (val > 32767) val = 32767;
                ctx_buf[(c0 + d) * N + i] = (int16_t)val;
            }
        }
    }

    /* o_proj(ctx -> h_buf) + unclamped residual into buf_a */
    v3_conv(ctx_buf, h_buf, 1, N, &mh->o_proj, w_tmp, 0);
    int n_tot = C * N;
    for (int i = 0; i < n_tot; i++) {
        int32_t v = (int32_t)buf_a[i] + (int32_t)h_buf[i];
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        buf_a[i] = (int16_t)v;
    }
}

/* Full v3 ADM U-Net Forward Pass: x_in [in_ch*32*32] -> v_out [in_ch*32*32] */
static void v3_unet_forward(
    const ModelV3 *m, const WorkV3 *wk,
    const int16_t *x_in, int16_t *v_out, int t_idx, int cls_id
) {
    int16_t *buf_a = wk->pool;            /* 384 KB */
    int16_t *buf_b = wk->pool + 196608;   /* 128 KB */
    int16_t *buf_c = wk->pool + 262144;   /* 128 KB */
    int16_t *skips[3] = { wk->s1, wk->s2, wk->s3 };
    int G = (int)m->gn_groups;
    int16_t t_h[128], t_emb[128];

    /* 1. Compute time_mlp(t_sin) + class_emb[cls_id], then SiLU(t_emb) for AdaGN */
    v3_conv(m->t_sin_q11 + (size_t)t_idx * 64, t_h, 1, 1, &m->t_fc1, wk->w_tmp, 0);
    v3_silu_inplace(t_h, 128);
    v3_conv(t_h, t_emb, 1, 1, &m->t_fc2, wk->w_tmp, 0);
    const int16_t *cemb = m->class_emb_q11 + cls_id * 128;
    for (int i = 0; i < 128; i++) {
        int32_t v = (int32_t)t_emb[i] + (int32_t)cemb[i];
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        t_emb[i] = v3_silu_q11(v);
    }

    /* 2. Input conv: in_ch -> c0 @ 32x32 */
    v3_conv(x_in, buf_a, 32, 32, &m->in_conv, wk->w_tmp, 0);

    /* 3. Encoder levels 0..2 (32, 16, 8) */
    int sz = 32;
    for (int lvl = 0; lvl < 3; lvl++) {
        int c = (int)m->ch[lvl];
        for (uint32_t r = 0; r < m->num_res; r++) {
            v3_resblock_inplace(buf_a, buf_b, buf_c, sz, sz, G, &m->enc_res[lvl][r], t_emb, wk->w_tmp);
        }
        if (m->attn_mask & (1u << lvl)) {
            v3_mhsa_inplace(buf_a, buf_b, buf_c, c, sz * sz, G, &m->enc_attn[lvl], wk->w_tmp);
        }
        v3_memcpy(skips[lvl], buf_a, (size_t)c * sz * sz * sizeof(int16_t));
        v3_avgpool2x2(buf_a, buf_b, c, sz, sz);
        sz >>= 1;
        v3_memcpy(buf_a, buf_b, (size_t)c * sz * sz * sizeof(int16_t));
    }

    /* 4. Bottleneck level 3 (4x4) */
    v3_resblock_inplace(buf_a, buf_b, buf_c, 4, 4, G, &m->bot_res[0], t_emb, wk->w_tmp);
    if (m->attn_mask & (1u << 3)) {
        v3_mhsa_inplace(buf_a, buf_b, buf_c, (int)m->ch[3], 16, G, &m->bot_attn, wk->w_tmp);
    }
    v3_resblock_inplace(buf_a, buf_b, buf_c, 4, 4, G, &m->bot_res[1], t_emb, wk->w_tmp);

    /* 5. Decoder levels 2..0 (8, 16, 32) */
    sz = 4;
    for (int lvl = 2; lvl >= 0; lvl--) {
        int c_up = (int)m->ch[lvl + 1];
        int c_sk = (int)m->ch[lvl];
        v3_memcpy(buf_b, buf_a, (size_t)c_up * sz * sz * sizeof(int16_t));
        v3_upsample2x_bilinear(buf_b, buf_a, c_up, sz, sz);
        sz <<= 1;
        v3_memcpy(buf_a + (size_t)c_up * sz * sz, skips[lvl], (size_t)c_sk * sz * sz * sizeof(int16_t));
        for (uint32_t r = 0; r < m->num_res; r++) {
            v3_resblock_inplace(buf_a, buf_b, buf_c, sz, sz, G, &m->dec_res[lvl][r], t_emb, wk->w_tmp);
        }
        if (m->attn_mask & (1u << lvl)) {
            v3_mhsa_inplace(buf_a, buf_b, buf_c, c_sk, sz * sz, G, &m->dec_attn[lvl], wk->w_tmp);
        }
    }

    /* 6. Output head: GN + SiLU + out_conv */
    v3_groupnorm_inplace(buf_a, (int)m->ch[0], 32 * 32, G, &m->out_gn);
    v3_silu_inplace(buf_a, (int)m->ch[0] * 32 * 32);
    v3_conv(buf_a, v_out, 32, 32, &m->out_conv, wk->w_tmp, 0);
}

/* Compute guided velocity v(x_cur, t_idx) into v_dst (Autoguidance if flags_v3&2, else CFG) */
static void v3_eval_velocity(
    const ModelV3 *m, const WorkV3 *wk,
    const int16_t *x_cur, int16_t *v_dst, int t_idx, int cls_id
) {
    uint32_t t_val = m->t_q16[t_idx];
    int in_interval = (m->cfg_scale_q8 > 256 && t_val >= m->cfg_tmin_q16 && t_val <= m->cfg_tmax_q16);
    int n = (int)m->in_ch * 32 * 32;
    if (cls_id < 0 || (uint32_t)cls_id >= m->num_classes) cls_id = 1;

    if (in_interval && (m->flags_v3 & 2u) && m->bad_model) {
        /* Karras Autoguidance: guide strong model with tiny bad-model companion (~3% MACs) */
        v3_unet_forward(m->bad_model, wk, x_cur, wk->v_u, t_idx, cls_id);
        v3_unet_forward(m,            wk, x_cur, v_dst,   t_idx, cls_id);
        for (int i = 0; i < n; i++) {
            int32_t vb = (int32_t)wk->v_u[i];
            int32_t vg = (int32_t)v_dst[i];
            int32_t v = vb + (((int32_t)m->cfg_scale_q8 * (vg - vb) + 128) >> 8);
            if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
            v_dst[i] = (int16_t)v;
        }
    } else if (in_interval) {
        v3_unet_forward(m, wk, x_cur, wk->v_u, t_idx, 2);      /* uncond */
        v3_unet_forward(m, wk, x_cur, v_dst,   t_idx, cls_id); /* cond */
        for (int i = 0; i < n; i++) {
            int32_t vu = (int32_t)wk->v_u[i];
            int32_t vc = (int32_t)v_dst[i];
            int32_t v = vu + (((int32_t)m->cfg_scale_q8 * (vc - vu) + 128) >> 8);
            if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
            v_dst[i] = (int16_t)v;
        }
    } else {
        v3_unet_forward(m, wk, x_cur, v_dst, t_idx, cls_id);
    }
}

/* One Rectified Flow ODE step (s = 0..rf_steps-1). Writes x0_pred into wk->x_tmp (Q4.11). */
static void v3_rf_step(const ModelV3 *m, const WorkV3 *wk, uint32_t s, int cls_id) {
    int n = (int)m->in_ch * 32 * 32;
    uint32_t t_cur  = m->t_q16[s];
    uint32_t t_next = m->t_q16[s + 1];
    int64_t  dt_q16 = (int64_t)(t_cur - t_next);

    if (m->solver == 1) {
        /* 2nd-Order Adams-Bashforth (AB2): wk->v2 holds v_prev across steps */
        v3_eval_velocity(m, wk, wk->x, wk->v1, (int)s, cls_id);
        for (int i = 0; i < n; i++) {
            int32_t v_eff = (s == 0) ? (int32_t)wk->v1[i] : ((3 * (int32_t)wk->v1[i] - (int32_t)wk->v2[i] + 1) >> 1);
            wk->v2[i] = wk->v1[i];
            int32_t x0 = (int32_t)wk->x[i] - (int32_t)(((int64_t)t_cur * (int64_t)wk->v1[i] + 32768) >> 16);
            if (x0 < -V3_Q11_ONE) x0 = -V3_Q11_ONE; else if (x0 > V3_Q11_ONE) x0 = V3_Q11_ONE;
            wk->x_tmp[i] = (int16_t)x0;
            int32_t xn = (int32_t)wk->x[i] - (int32_t)((dt_q16 * (int64_t)v_eff + 32768) >> 16);
            if (xn < -32768) xn = -32768; else if (xn > 32767) xn = 32767;
            wk->x[i] = (int16_t)xn;
        }
    } else if (m->solver == 2 && s < m->rf_steps - 1) {
        /* 2nd-Order Heun (RK2) */
        v3_eval_velocity(m, wk, wk->x, wk->v1, (int)s, cls_id);
        for (int i = 0; i < n; i++) {
            int32_t xp = (int32_t)wk->x[i] - (int32_t)((dt_q16 * (int64_t)wk->v1[i] + 32768) >> 16);
            if (xp < -32768) xp = -32768; else if (xp > 32767) xp = 32767;
            wk->x_tmp[i] = (int16_t)xp;
        }
        v3_eval_velocity(m, wk, wk->x_tmp, wk->v2, (int)(s + 1), cls_id);
        for (int i = 0; i < n; i++) {
            int32_t v_avg = ((int32_t)wk->v1[i] + (int32_t)wk->v2[i] + 1) >> 1;
            int32_t x0 = (int32_t)wk->x[i] - (int32_t)(((int64_t)t_cur * (int64_t)v_avg + 32768) >> 16);
            if (x0 < -V3_Q11_ONE) x0 = -V3_Q11_ONE; else if (x0 > V3_Q11_ONE) x0 = V3_Q11_ONE;
            wk->x_tmp[i] = (int16_t)x0;
            int32_t xn = (int32_t)wk->x[i] - (int32_t)((dt_q16 * (int64_t)v_avg + 32768) >> 16);
            if (xn < -32768) xn = -32768; else if (xn > 32767) xn = 32767;
            wk->x[i] = (int16_t)xn;
        }
    } else {
        /* Euler (or final step of Heun at t_next == 0) */
        v3_eval_velocity(m, wk, wk->x, wk->v1, (int)s, cls_id);
        for (int i = 0; i < n; i++) {
            int32_t x0 = (int32_t)wk->x[i] - (int32_t)(((int64_t)t_cur * (int64_t)wk->v1[i] + 32768) >> 16);
            if (x0 < -V3_Q11_ONE) x0 = -V3_Q11_ONE; else if (x0 > V3_Q11_ONE) x0 = V3_Q11_ONE;
            wk->x_tmp[i] = (int16_t)x0;
            int32_t xn = (int32_t)wk->x[i] - (int32_t)((dt_q16 * (int64_t)wk->v1[i] + 32768) >> 16);
            if (s == m->rf_steps - 1) {
                if (xn < -V3_Q11_ONE) xn = -V3_Q11_ONE; else if (xn > V3_Q11_ONE) xn = V3_Q11_ONE;
            } else {
                if (xn < -32768) xn = -32768; else if (xn > 32767) xn = 32767;
            }
            wk->x[i] = (int16_t)xn;
        }
    }
}

/* Phase-Level Streamed Stage-2 64->128 ESRGAN runner (called AFTER Stage-1 weights are freed!) */
static void v3_run_stage2(
    const Stage2ESR *s2, int16_t *w_tmp,
    const int16_t *img64, int16_t *esr_a, int16_t *esr_b, int16_t *out128
) {
    v3_upsample2x_bilinear(img64, out128, 3, 64, 64);
    v3_conv(img64, esr_a, 64, 64, &s2->in_conv, w_tmp, 1);
    int16_t *cur = esr_a, *nxt = esr_b;
    for (uint32_t i = 0; i < s2->n_res; i++) {
        v3_conv(cur, nxt, 64, 64, &s2->res[i], w_tmp, 2);
        int16_t *t = cur; cur = nxt; nxt = t;
    }
    v3_conv(cur, nxt, 64, 64, &s2->up_conv, w_tmp, 0);
    v3_pixel_shuffle_2x(nxt, cur, 3, 64, 64);
    for (int i = 0; i < 3 * 128 * 128; i++) {
        int32_t v = (int32_t)out128[i] + (int32_t)cur[i];
        if (v < -V3_Q11_ONE) v = -V3_Q11_ONE; else if (v > V3_Q11_ONE) v = V3_Q11_ONE;
        out128[i] = (int16_t)v;
    }
}

/* Unpack final RGB image (32x32, 64x64, or 128x128 if flags_v3 & 1) into out_rgb (Q4.11).
 * For 128x128, uses wk->pool (esr_a: 256KB + esr_b: 256KB + out128: 96KB = 608KB <= 640KB)! */
static int v3_decode_output(const ModelV3 *m, const WorkV3 *wk, const int16_t *src_x, int16_t *out_rgb) {
    if (m->in_ch == 3) {
        for (int i = 0; i < 3 * 32 * 32; i++) {
            int32_t v = src_x[i];
            if (v < -V3_Q11_ONE) v = -V3_Q11_ONE; else if (v > V3_Q11_ONE) v = V3_Q11_ONE;
            out_rgb[i] = (int16_t)v;
        }
        return 32;
    }

    /* in_ch == 12 -> PixelShuffle 2x to 64x64x3 (24 KB) */
    int16_t *img64 = (m->flags_v3 & 1u) ? wk->s1 : out_rgb;
    v3_pixel_shuffle_2x(src_x, img64, 3, 32, 32);
    for (int i = 0; i < 3 * 64 * 64; i++) {
        if (img64[i] < -V3_Q11_ONE) img64[i] = -V3_Q11_ONE;
        else if (img64[i] > V3_Q11_ONE) img64[i] = V3_Q11_ONE;
    }
    if (!(m->flags_v3 & 1u)) return 64;

    /* Optional 128x128 Late-PixelShuffle ESRGAN (3->32, 3x 32->32 res>>2, 32->12 -> PS2x + bilinear) */
    int16_t *esr_a = wk->pool;          /* 256 KB: 32*64*64 */
    int16_t *esr_b = wk->pool + 131072; /* 256 KB: 32*64*64 */
    v3_upsample2x_bilinear(img64, out_rgb, 3, 64, 64); /* 96 KB */
    v3_conv(img64, esr_a, 64, 64, &m->esr128[0], wk->w_tmp, 1);
    v3_conv(esr_a, esr_b, 64, 64, &m->esr128[1], wk->w_tmp, 2);
    v3_conv(esr_b, esr_a, 64, 64, &m->esr128[2], wk->w_tmp, 2);
    v3_conv(esr_a, esr_b, 64, 64, &m->esr128[3], wk->w_tmp, 2);
    v3_conv(esr_b, esr_a, 64, 64, &m->esr128[4], wk->w_tmp, 0); /* 12*64*64 = 96 KB */
    v3_pixel_shuffle_2x(esr_a, esr_b, 3, 64, 64);               /* 3*128*128 = 96 KB */
    for (int i = 0; i < 3 * 128 * 128; i++) {
        int32_t v = (int32_t)out_rgb[i] + (int32_t)esr_b[i];
        if (v < -V3_Q11_ONE) v = -V3_Q11_ONE; else if (v > V3_Q11_ONE) v = V3_Q11_ONE;
        out_rgb[i] = (int16_t)v;
    }
    return 128;
}

#endif /* PERSIAN_V3_H */
