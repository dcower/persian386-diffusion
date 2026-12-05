/*
 * PERSIAN386 v4 Pure-Integer Latent DiT + f=4 GAN-VAE Decoder Engine
 * (shared by persian386.c and persian_wasm.c, depends on persian_v3.h primitives)
 *
 * Format: PERSIAN.BIN version=4 (matches #183/#185/#186/#188 byte-for-byte)
 *   - 16x16x4 bounded latent Rectified Flow DiT (patch=2 -> N=64 tokens, d=192, 3H x 64, L=11)
 *   - RMSNorm (exact isqrt64) + 513-entry GELU LUT + AdaLN-Single + 3-Head MHSA
 *   - Pure INT8 DiT linear layers + INT16 patch/unpatch (~4.94 MB)
 *   - f=4 GAN-VAE Conv Decoder (16x16x4 -> 64x64x3, ~374 KB) + optional esr128[5] (flags_v4 & 1)
 */

#ifndef PERSIAN_V4_H
#define PERSIAN_V4_H

#include "persian_v3.h"

#define V4_MAX_DEPTH 16

/* 513-entry GELU LUT covering [-8.0, +8.0] in Q4.11 (step = 1/32 = 64 LSB, max err 1.1 LSB) */
static const int16_t V4_GELU_LUT[513] = {
        0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
        0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
        0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
        0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
        0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
        0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
        0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
        0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
        0,     0,     0,     0,     0,     0,    -1,    -1,    -1,    -1,    -1,    -1,    -1,    -1,    -1,    -1,
       -2,    -2,    -2,    -2,    -3,    -3,    -3,    -3,    -4,    -4,    -5,    -5,    -6,    -6,    -7,    -8,
       -8,    -9,   -10,   -11,   -12,   -13,   -14,   -15,   -17,   -18,   -20,   -21,   -23,   -25,   -27,   -29,
      -32,   -34,   -37,   -40,   -43,   -46,   -49,   -53,   -56,   -60,   -64,   -69,   -73,   -78,   -83,   -88,
      -93,   -99,  -105,  -111,  -117,  -123,  -130,  -137,  -144,  -151,  -158,  -166,  -173,  -181,  -189,  -197,
     -205,  -213,  -222,  -230,  -238,  -246,  -254,  -263,  -270,  -278,  -286,  -293,  -300,  -307,  -313,  -319,
     -325,  -330,  -335,  -339,  -342,  -345,  -347,  -348,  -348,  -348,  -346,  -344,  -340,  -336,  -330,  -324,
     -316,  -307,  -296,  -285,  -272,  -257,  -241,  -224,  -205,  -185,  -163,  -140,  -115,   -89,   -61,   -31,
        0,    33,    67,   103,   141,   180,   221,   263,   307,   352,   399,   447,   496,   547,   600,   653,
      708,   764,   822,   880,   940,  1000,  1062,  1124,  1188,  1252,  1317,  1383,  1450,  1517,  1585,  1654,
     1723,  1793,  1863,  1933,  2004,  2075,  2146,  2218,  2290,  2361,  2434,  2506,  2578,  2650,  2722,  2795,
     2867,  2939,  3011,  3083,  3155,  3226,  3298,  3369,  3440,  3511,  3582,  3653,  3723,  3793,  3863,  3933,
     4003,  4072,  4141,  4210,  4279,  4347,  4416,  4484,  4552,  4619,  4687,  4754,  4821,  4888,  4955,  5022,
     5088,  5155,  5221,  5287,  5353,  5419,  5484,  5550,  5615,  5681,  5746,  5811,  5876,  5941,  6006,  6071,
     6136,  6200,  6265,  6330,  6394,  6459,  6523,  6588,  6652,  6717,  6781,  6845,  6909,  6974,  7038,  7102,
     7166,  7231,  7295,  7359,  7423,  7487,  7551,  7615,  7679,  7743,  7807,  7872,  7936,  8000,  8064,  8128,
     8192,  8256,  8320,  8384,  8448,  8512,  8576,  8640,  8704,  8768,  8832,  8896,  8960,  9024,  9088,  9152,
     9216,  9280,  9344,  9408,  9472,  9536,  9600,  9664,  9728,  9792,  9856,  9920,  9984, 10048, 10112, 10176,
    10240, 10304, 10368, 10432, 10496, 10560, 10624, 10688, 10752, 10816, 10880, 10944, 11008, 11072, 11136, 11200,
    11264, 11328, 11392, 11456, 11520, 11584, 11648, 11712, 11776, 11840, 11904, 11968, 12032, 12096, 12160, 12224,
    12288, 12352, 12416, 12480, 12544, 12608, 12672, 12736, 12800, 12864, 12928, 12992, 13056, 13120, 13184, 13248,
    13312, 13376, 13440, 13504, 13568, 13632, 13696, 13760, 13824, 13888, 13952, 14016, 14080, 14144, 14208, 14272,
    14336, 14400, 14464, 14528, 14592, 14656, 14720, 14784, 14848, 14912, 14976, 15040, 15104, 15168, 15232, 15296,
    15360, 15424, 15488, 15552, 15616, 15680, 15744, 15808, 15872, 15936, 16000, 16064, 16128, 16192, 16256, 16320,
    16384
};

static int16_t v4_gelu_q11(int32_t x) {
    if (x <= -16384) return 0;
    if (x >= 16384) return (x > 32767) ? 32767 : (int16_t)x;
    int32_t u = x + 16384;
    int32_t idx = u >> 6;
    int32_t frac = u & 63;
    int32_t v0 = V4_GELU_LUT[idx];
    int32_t v1 = V4_GELU_LUT[idx + 1];
    return (int16_t)(v0 + (((v1 - v0) * frac + 32) >> 6));
}

typedef struct {
    const int16_t *ada_bias_q11;    /* [6*d] */
    const int16_t *norm1_gamma_q11; /* [d] */
    ConvV3         qkv_proj;        /* d -> 3*d (k=1) */
    ConvV3         o_proj;          /* d -> d (k=1) */
    const int16_t *norm2_gamma_q11; /* [d] */
    ConvV3         mlp_fc1;         /* d -> mlp_dim (k=1) */
    ConvV3         mlp_fc2;         /* mlp_dim -> d (k=1) */
} DiTBlockV4;

typedef struct {
    GNV3   gn1;
    ConvV3 conv1;
    GNV3   gn2;
    ConvV3 conv2;
    int    has_skip;
    ConvV3 skip_conv;
} VAEResBlockV4;

typedef struct {
    uint32_t rf_steps;
    uint32_t solver;        /* 0=Euler, 1=AB2, 2=Heun */
    uint32_t latent_h;      /* 16 */
    uint32_t latent_w;      /* 16 */
    uint32_t latent_c;      /* 4 */
    uint32_t patch_size;    /* 2 */
    uint32_t d_model;       /* 192 */
    uint32_t num_heads;     /* 3 */
    uint32_t depth;         /* 11 */
    uint32_t mlp_dim;       /* 768 */
    uint32_t num_classes;   /* 3 or 8 */
    uint32_t cfg_scale_q8;
    uint32_t cfg_tmin_q16;
    uint32_t cfg_tmax_q16;
    uint32_t vae_ch[3];     /* 112, 64, 32 */
    uint32_t vae_gn_groups; /* 16 */
    uint32_t flags_v4;      /* bit0 = esr128[5] */

    uint32_t t_q16[V3_MAX_STEPS + 1];
    const int16_t *t_sin_q11;       /* [(rf_steps+1)*64] */
    ConvV3         t_fc1;           /* 64 -> d */
    ConvV3         t_fc2;           /* d -> d */
    const int16_t *class_emb_q11;   /* [num_classes*d] */
    ConvV3         adaln_global;    /* d -> 6*d */

    ConvV3         patch_proj;      /* 16 -> d (INT16) */
    const int16_t *pos_emb_q11;     /* [d * N] channel-first */
    DiTBlockV4     blocks[V4_MAX_DEPTH];
    ConvV3         final_ada;       /* d -> 2*d [shift, scale] */
    const int16_t *final_norm_gamma;/* [d] */
    ConvV3         final_proj;      /* d -> 16 (INT16) */

    /* f=4 GAN-VAE Conv Decoder (16x16x4 -> 64x64x3) */
    ConvV3        dec_in;           /* 4 -> vae_ch[0] (INT16) */
    VAEResBlockV4 dec_res[3];       /* 16x16, 32x32, 64x64 */
    GNV3          dec_out_gn;       /* vae_ch[2] */
    ConvV3        dec_out;          /* vae_ch[2] -> 3 (INT16) */
    ConvV3        esr128[5];        /* flags_v4 & 1 */
} ModelV4;

typedef struct {
    int16_t *pool;    /* 1024 KB = 524288 int16 (covers VAE 512K+256K+256K & all DiT scratch) */
    int16_t *z;       /* 2 KB: 4*16*16 = 1024 int16 */
    int16_t *v1;      /* 2 KB */
    int16_t *v2;      /* 2 KB */
    int16_t *v_u;     /* 2 KB */
    int16_t *z_tmp;   /* 2 KB */
    int16_t *w_tmp;   /* 12 KB */
} WorkV4;

static int v4_parse_vae_res(const uint8_t **pp, const uint8_t *end, uint32_t ic, uint32_t oc, VAEResBlockV4 *rb) {
    if (v3_parse_gn(pp, end, ic, &rb->gn1) != 0) return -1;
    if (v3_parse_conv(pp, end, &rb->conv1) != 0) return -1;
    if (v3_parse_gn(pp, end, oc, &rb->gn2) != 0) return -1;
    if (v3_parse_conv(pp, end, &rb->conv2) != 0) return -1;
    rb->has_skip = (ic != oc) ? 1 : 0;
    if (rb->has_skip && v3_parse_conv(pp, end, &rb->skip_conv) != 0) return -1;
    return 0;
}

static int v4_init_model(const uint8_t *buf, size_t len, ModelV4 *m) {
    if (len < 88) return -1;
    const uint8_t *p = buf + 8, *end = buf + len;
    if (v3_read_u32(p) != 4) return -2;
    p += 4;
    m->rf_steps      = v3_read_u32(p); p += 4;
    m->solver        = v3_read_u32(p); p += 4;
    m->latent_h      = v3_read_u32(p); p += 4;
    m->latent_w      = v3_read_u32(p); p += 4;
    m->latent_c      = v3_read_u32(p); p += 4;
    m->patch_size    = v3_read_u32(p); p += 4;
    m->d_model       = v3_read_u32(p); p += 4;
    m->num_heads     = v3_read_u32(p); p += 4;
    m->depth         = v3_read_u32(p); p += 4;
    m->mlp_dim       = v3_read_u32(p); p += 4;
    m->num_classes   = v3_read_u32(p); p += 4;
    m->cfg_scale_q8  = v3_read_u32(p); p += 4;
    m->cfg_tmin_q16  = v3_read_u32(p); p += 4;
    m->cfg_tmax_q16  = v3_read_u32(p); p += 4;
    m->vae_ch[0]     = v3_read_u32(p); p += 4;
    m->vae_ch[1]     = v3_read_u32(p); p += 4;
    m->vae_ch[2]     = v3_read_u32(p); p += 4;
    m->vae_gn_groups = v3_read_u32(p); p += 4;
    m->flags_v4      = v3_read_u32(p); p += 4;

    if (m->num_classes == 0) m->num_classes = 3;
    if (m->rf_steps == 0 || m->rf_steps > V3_MAX_STEPS ||
        m->depth == 0 || m->depth > V4_MAX_DEPTH ||
        m->latent_h != 16 || m->latent_w != 16 || m->latent_c != 4 || m->patch_size != 2 ||
        m->d_model > 256 || m->mlp_dim > 1024 || m->num_heads == 0 || (m->d_model % m->num_heads) != 0) {
        return -3;
    }

    size_t t_cnt = (size_t)(m->rf_steps + 1);
    size_t d = (size_t)m->d_model;
    size_t N = (size_t)((m->latent_h / m->patch_size) * (m->latent_w / m->patch_size)); /* 64 */
    if (p + t_cnt * 4 + t_cnt * 64 * 2 > end) return -4;
    for (size_t i = 0; i < t_cnt; i++) { m->t_q16[i] = v3_read_u32(p); p += 4; }
    m->t_sin_q11 = (const int16_t *)p; p += t_cnt * 64 * 2;

    if (v3_parse_conv(&p, end, &m->t_fc1) != 0) return -5;
    if (v3_parse_conv(&p, end, &m->t_fc2) != 0) return -6;
    if (p + (size_t)m->num_classes * d * 2 > end) return -7;
    m->class_emb_q11 = (const int16_t *)p; p += (size_t)m->num_classes * d * 2;
    if (v3_parse_conv(&p, end, &m->adaln_global) != 0) return -8;

    if (v3_parse_conv(&p, end, &m->patch_proj) != 0) return -9;
    if (p + d * N * 2 > end) return -10;
    m->pos_emb_q11 = (const int16_t *)p; p += d * N * 2;

    for (uint32_t l = 0; l < m->depth; l++) {
        DiTBlockV4 *b = &m->blocks[l];
        if (p + 6 * d * 2 + d * 2 > end) return -11;
        b->ada_bias_q11    = (const int16_t *)p; p += 6 * d * 2;
        b->norm1_gamma_q11 = (const int16_t *)p; p += d * 2;
        if (v3_parse_conv(&p, end, &b->qkv_proj) != 0) return -12;
        if (v3_parse_conv(&p, end, &b->o_proj) != 0) return -13;
        if (p + d * 2 > end) return -14;
        b->norm2_gamma_q11 = (const int16_t *)p; p += d * 2;
        if (v3_parse_conv(&p, end, &b->mlp_fc1) != 0) return -15;
        if (v3_parse_conv(&p, end, &b->mlp_fc2) != 0) return -16;
    }

    if (v3_parse_conv(&p, end, &m->final_ada) != 0) return -17;
    if (p + d * 2 > end) return -18;
    m->final_norm_gamma = (const int16_t *)p; p += d * 2;
    if (v3_parse_conv(&p, end, &m->final_proj) != 0) return -19;

    /* f=4 GAN-VAE Conv Decoder */
    if (v3_parse_conv(&p, end, &m->dec_in) != 0) return -20;
    if (v4_parse_vae_res(&p, end, m->vae_ch[0], m->vae_ch[0], &m->dec_res[0]) != 0) return -21;
    if (v4_parse_vae_res(&p, end, m->vae_ch[0], m->vae_ch[1], &m->dec_res[1]) != 0) return -22;
    if (v4_parse_vae_res(&p, end, m->vae_ch[1], m->vae_ch[2], &m->dec_res[2]) != 0) return -23;
    if (v3_parse_gn(&p, end, m->vae_ch[2], &m->dec_out_gn) != 0) return -24;
    if (v3_parse_conv(&p, end, &m->dec_out) != 0) return -25;

    if (m->flags_v4 & 1u) {
        for (int i = 0; i < 5; i++) {
            if (v3_parse_conv(&p, end, &m->esr128[i]) != 0) return -26;
        }
    }
    return 0;
}

/* Channel-first [d, N] RMSNorm + affine modulation: out[c, n] = ((2048 + scale[c]) * rms_norm(x)[c, n] >> 11) + shift[c] */
static void v4_rmsnorm_mod(
    const int16_t *x, int16_t *out, int d, int N,
    const int16_t *gamma, const int32_t *shift, const int32_t *scale
) {
    for (int n = 0; n < N; n++) {
        uint64_t sq_sum = 0;
        for (int c = 0; c < d; c++) {
            int64_t v = (int64_t)x[c * N + n];
            sq_sum += (uint64_t)(v * v);
        }
        uint64_t ms_q22 = sq_sum / (uint64_t)d;
        uint32_t rms_q17 = v3_isqrt64((ms_q22 + 42u) << 12);
        if (rms_q17 == 0) rms_q17 = 1;
        uint32_t inv_rms_q16 = (uint32_t)(((uint64_t)1 << 33) / rms_q17);
        for (int c = 0; c < d; c++) {
            int64_t m_g = ((int64_t)inv_rms_q16 * (int64_t)gamma[c] + 1024) >> 11;
            int64_t xn  = ((int64_t)x[c * N + n] * m_g + 32768) >> 16; /* Q4.11 */
            int64_t mod = (((int64_t)(V3_Q11_ONE + scale[c]) * xn + 1024) >> 11) + shift[c];
            if (mod < -32768) mod = -32768; else if (mod > 32767) mod = 32767;
            out[c * N + n] = (int16_t)mod;
        }
    }
}

/* PixelUnshuffle 2x: (C, 2H, 2W) -> (4C, H, W) matching nn.PixelUnshuffle(2) */
static void v4_pixel_unshuffle_2x(const int16_t *in, int16_t *out, int C, int H, int W) {
    int H2 = H << 1, W2 = W << 1, hw = H * W, hw2 = H2 * W2;
    for (int c = 0; c < C; c++) {
        const int16_t *src = in + c * hw2;
        for (int dy = 0; dy < 2; dy++) {
            for (int dx = 0; dx < 2; dx++) {
                int16_t *dst = out + (c * 4 + dy * 2 + dx) * hw;
                for (int y = 0; y < H; y++) {
                    const int16_t *srow = src + (y * 2 + dy) * W2 + dx;
                    int16_t *drow = dst + y * W;
                    for (int x = 0; x < W; x++) drow[x] = srow[x * 2];
                }
            }
        }
    }
}

/* Latent DiT Forward Pass: z_in [4*16*16] -> v_out [4*16*16] */
static void v4_dit_forward(
    const ModelV4 *m, const WorkV4 *wk,
    const int16_t *z_in, int16_t *v_out, int t_idx, int cls_id
) {
    int d = (int)m->d_model;
    int nh = (int)m->num_heads;
    int dh = d / nh;
    int N = 64; /* 8x8 patches */
    int mlp_dim = (int)m->mlp_dim;

    /* Carve scratch cleanly inside wk->pool (total ~160 KB << 1024 KB) */
    int16_t *x_tok   = wk->pool;                    /* d*N <= 16384 int16 (32 KB) */
    int16_t *h_tok   = x_tok + 16384;               /* 32 KB */
    int16_t *o_tok   = h_tok + 16384;               /* 32 KB */
    int16_t *big_buf = o_tok + 16384;               /* mlp_dim*N <= 65536 int16 (128 KB) */
    int16_t *patch16 = big_buf + 65536;             /* 16*64 = 1024 int16 (2 KB) */

    int16_t t_h[256], t_emb[256], ada_g[1536], final_ada_v[512];
    int32_t ada_blk[1536], f_shift[256], f_scale[256];

    /* 1. Time + Class embedding + global AdaLN-Single */
    v3_conv(m->t_sin_q11 + (size_t)t_idx * 64, t_h, 1, 1, &m->t_fc1, wk->w_tmp, 0);
    v3_silu_inplace(t_h, d);
    v3_conv(t_h, t_emb, 1, 1, &m->t_fc2, wk->w_tmp, 0);
    const int16_t *cemb = m->class_emb_q11 + cls_id * d;
    for (int i = 0; i < d; i++) {
        int32_t v = (int32_t)t_emb[i] + (int32_t)cemb[i];
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        t_emb[i] = v3_silu_q11(v);
    }
    v3_conv(t_emb, ada_g, 1, 1, &m->adaln_global, wk->w_tmp, 0);

    /* 2. Patchify (PixelUnshuffle 2x: 16x16x4 -> 8x8x16) + patch_proj + pos_emb */
    v4_pixel_unshuffle_2x(z_in, patch16, 4, 8, 8);
    v3_conv(patch16, x_tok, 1, N, &m->patch_proj, wk->w_tmp, 0);
    for (int i = 0; i < d * N; i++) {
        int32_t v = (int32_t)x_tok[i] + (int32_t)m->pos_emb_q11[i];
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        x_tok[i] = (int16_t)v;
    }

    /* 3. L DiT Blocks */
    for (uint32_t l = 0; l < m->depth; l++) {
        const DiTBlockV4 *b = &m->blocks[l];
        for (int i = 0; i < 6 * d; i++) ada_blk[i] = (int32_t)ada_g[i] + (int32_t)b->ada_bias_q11[i];
        const int32_t *shift_m = ada_blk;
        const int32_t *scale_m = ada_blk + d;
        const int32_t *gate_m  = ada_blk + 2 * d;
        const int32_t *shift_f = ada_blk + 3 * d;
        const int32_t *scale_f = ada_blk + 4 * d;
        const int32_t *gate_f  = ada_blk + 5 * d;

        /* Attention sub-block */
        v4_rmsnorm_mod(x_tok, h_tok, d, N, b->norm1_gamma_q11, shift_m, scale_m);
        v3_conv(h_tok, big_buf, 1, N, &b->qkv_proj, wk->w_tmp, 0);
        const int16_t *Q = big_buf;
        const int16_t *K = big_buf + d * N;
        const int16_t *V = big_buf + 2 * d * N;
        for (int hd = 0; hd < nh; hd++) {
            int c0 = hd * dh;
            for (int i = 0; i < N; i++) {
                int32_t scores[64], w[64];
                int32_t max_s = -2147483647, sum_w = 0;
                for (int j = 0; j < N; j++) {
                    int64_t dot = 0;
                    for (int k = 0; k < dh; k++) dot += (int64_t)Q[(c0 + k) * N + i] * (int64_t)K[(c0 + k) * N + j];
                    if (dh == 64) scores[j] = (int32_t)(dot >> 14); /* Q22 -> Q4.11 * 1/8 */
                    else scores[j] = (int32_t)((dot * 11585LL) >> 27);
                    if (scores[j] > max_s) max_s = scores[j];
                }
                for (int j = 0; j < N; j++) {
                    int32_t diff = (max_s - scores[j]) >> 6;
                    w[j] = (diff >= 256) ? 0 : (int32_t)V3_EXP_LUT[diff];
                    sum_w += w[j];
                }
                if (sum_w <= 0) sum_w = 1;
                for (int k = 0; k < dh; k++) {
                    int32_t acc = 0;
                    const int16_t *vk = V + (c0 + k) * N;
                    for (int j = 0; j < N; j++) acc += w[j] * (int32_t)vk[j];
                    int32_t val = (acc >= 0) ? ((acc + (sum_w >> 1)) / sum_w) : ((acc - (sum_w >> 1)) / sum_w);
                    if (val < -32768) val = -32768; else if (val > 32767) val = 32767;
                    h_tok[(c0 + k) * N + i] = (int16_t)val;
                }
            }
        }
        v3_conv(h_tok, o_tok, 1, N, &b->o_proj, wk->w_tmp, 0);
        for (int c = 0; c < d; c++) {
            int32_t g = gate_m[c];
            for (int n = 0; n < N; n++) {
                int32_t v = (int32_t)x_tok[c * N + n] + (int32_t)(((int64_t)g * (int64_t)o_tok[c * N + n] + 1024) >> 11);
                if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
                x_tok[c * N + n] = (int16_t)v;
            }
        }

        /* MLP sub-block */
        v4_rmsnorm_mod(x_tok, h_tok, d, N, b->norm2_gamma_q11, shift_f, scale_f);
        v3_conv(h_tok, big_buf, 1, N, &b->mlp_fc1, wk->w_tmp, 0);
        for (int i = 0; i < mlp_dim * N; i++) big_buf[i] = v4_gelu_q11(big_buf[i]);
        v3_conv(big_buf, o_tok, 1, N, &b->mlp_fc2, wk->w_tmp, 0);
        for (int c = 0; c < d; c++) {
            int32_t g = gate_f[c];
            for (int n = 0; n < N; n++) {
                int32_t v = (int32_t)x_tok[c * N + n] + (int32_t)(((int64_t)g * (int64_t)o_tok[c * N + n] + 1024) >> 11);
                if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
                x_tok[c * N + n] = (int16_t)v;
            }
        }
    }

    /* 4. Final AdaLN + Unpatchify (PixelShuffle 2x: 8x8x16 -> 16x16x4) */
    v3_conv(t_emb, final_ada_v, 1, 1, &m->final_ada, wk->w_tmp, 0);
    for (int i = 0; i < d; i++) { f_shift[i] = final_ada_v[i]; f_scale[i] = final_ada_v[d + i]; }
    v4_rmsnorm_mod(x_tok, h_tok, d, N, m->final_norm_gamma, f_shift, f_scale);
    v3_conv(h_tok, patch16, 1, N, &m->final_proj, wk->w_tmp, 0);
    v3_pixel_shuffle_2x(patch16, v_out, 4, 8, 8);
}

static void v4_eval_velocity(const ModelV4 *m, const WorkV4 *wk, const int16_t *z_cur, int16_t *v_dst, int t_idx, int cls_id) {
    uint32_t t_val = m->t_q16[t_idx];
    int in_iv = (m->cfg_scale_q8 > 256 && t_val >= m->cfg_tmin_q16 && t_val <= m->cfg_tmax_q16);
    int n = 4 * 16 * 16;
    if (cls_id < 0 || (uint32_t)cls_id >= m->num_classes) cls_id = 1;
    if (in_iv) {
        v4_dit_forward(m, wk, z_cur, wk->v_u, t_idx, 2);
        v4_dit_forward(m, wk, z_cur, v_dst,   t_idx, cls_id);
        for (int i = 0; i < n; i++) {
            int32_t vu = wk->v_u[i], vc = v_dst[i];
            int32_t v = vu + (((int32_t)m->cfg_scale_q8 * (vc - vu) + 128) >> 8);
            if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
            v_dst[i] = (int16_t)v;
        }
    } else {
        v4_dit_forward(m, wk, z_cur, v_dst, t_idx, cls_id);
    }
}

/* One Latent Rectified Flow step; writes z0_pred into wk->z_tmp */
static void v4_rf_step(const ModelV4 *m, const WorkV4 *wk, uint32_t s, int cls_id) {
    int n = 4 * 16 * 16;
    uint32_t t_cur = m->t_q16[s], t_next = m->t_q16[s + 1];
    int64_t dt_q16 = (int64_t)(t_cur - t_next);

    if (m->solver == 1) {
        v4_eval_velocity(m, wk, wk->z, wk->v1, (int)s, cls_id);
        for (int i = 0; i < n; i++) {
            int32_t ve = (s == 0) ? (int32_t)wk->v1[i] : ((3 * (int32_t)wk->v1[i] - (int32_t)wk->v2[i] + 1) >> 1);
            wk->v2[i] = wk->v1[i];
            int32_t z0 = (int32_t)wk->z[i] - (int32_t)(((int64_t)t_cur * (int64_t)wk->v1[i] + 32768) >> 16);
            if (z0 < -32768) z0 = -32768; else if (z0 > 32767) z0 = 32767;
            wk->z_tmp[i] = (int16_t)z0;
            int32_t zn = (int32_t)wk->z[i] - (int32_t)((dt_q16 * (int64_t)ve + 32768) >> 16);
            if (zn < -32768) zn = -32768; else if (zn > 32767) zn = 32767;
            wk->z[i] = (int16_t)zn;
        }
    } else if (m->solver == 2 && s < m->rf_steps - 1) {
        v4_eval_velocity(m, wk, wk->z, wk->v1, (int)s, cls_id);
        for (int i = 0; i < n; i++) {
            int32_t zp = (int32_t)wk->z[i] - (int32_t)((dt_q16 * (int64_t)wk->v1[i] + 32768) >> 16);
            if (zp < -32768) zp = -32768; else if (zp > 32767) zp = 32767;
            wk->z_tmp[i] = (int16_t)zp;
        }
        v4_eval_velocity(m, wk, wk->z_tmp, wk->v2, (int)(s + 1), cls_id);
        for (int i = 0; i < n; i++) {
            int32_t va = ((int32_t)wk->v1[i] + (int32_t)wk->v2[i] + 1) >> 1;
            int32_t z0 = (int32_t)wk->z[i] - (int32_t)(((int64_t)t_cur * (int64_t)va + 32768) >> 16);
            if (z0 < -32768) z0 = -32768; else if (z0 > 32767) z0 = 32767;
            wk->z_tmp[i] = (int16_t)z0;
            int32_t zn = (int32_t)wk->z[i] - (int32_t)((dt_q16 * (int64_t)va + 32768) >> 16);
            if (zn < -32768) zn = -32768; else if (zn > 32767) zn = 32767;
            wk->z[i] = (int16_t)zn;
        }
    } else {
        v4_eval_velocity(m, wk, wk->z, wk->v1, (int)s, cls_id);
        for (int i = 0; i < n; i++) {
            int32_t z0 = (int32_t)wk->z[i] - (int32_t)(((int64_t)t_cur * (int64_t)wk->v1[i] + 32768) >> 16);
            if (z0 < -32768) z0 = -32768; else if (z0 > 32767) z0 = 32767;
            wk->z_tmp[i] = (int16_t)z0;
            int32_t zn = (int32_t)wk->z[i] - (int32_t)((dt_q16 * (int64_t)wk->v1[i] + 32768) >> 16);
            if (zn < -32768) zn = -32768; else if (zn > 32767) zn = 32767;
            wk->z[i] = (int16_t)zn;
        }
    }
}

static void v4_vae_resblock(
    int16_t *buf_a, int16_t *buf_b, int16_t *buf_c,
    int H, int W, int G, const VAEResBlockV4 *rb, int16_t *w_tmp
) {
    int ic = (int)rb->conv1.in_c, oc = (int)rb->conv1.out_c, hw = H * W;
    if (rb->has_skip) v3_conv(buf_a, buf_c, H, W, &rb->skip_conv, w_tmp, 0);
    else v3_memcpy(buf_c, buf_a, (size_t)oc * hw * sizeof(int16_t));
    v3_groupnorm_inplace(buf_a, ic, hw, G, &rb->gn1);
    v3_silu_inplace(buf_a, ic * hw);
    v3_conv(buf_a, buf_b, H, W, &rb->conv1, w_tmp, 0);
    v3_groupnorm_inplace(buf_b, oc, hw, G, &rb->gn2);
    v3_silu_inplace(buf_b, oc * hw);
    v3_conv(buf_b, buf_a, H, W, &rb->conv2, w_tmp, 0);
    for (int i = 0; i < oc * hw; i++) {
        int32_t v = (int32_t)buf_a[i] + (int32_t)buf_c[i];
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        buf_a[i] = (int16_t)v;
    }
}

/* Decode 16x16x4 latent z_in -> 64x64x3 (or 128x128x3 if flags_v4 & 1) into out_rgb (Q4.11).
 * Uses wk->pool (buf_a: 512KB, buf_b: 256KB, buf_c: 256KB = 1024KB).
 * Caller should place out_rgb at wk->pool + 262144 (safe after decode) or separate 96KB buffer. */
static int v4_vae_decode(const ModelV4 *m, const WorkV4 *wk, const int16_t *z_in, int16_t *out_rgb, int run_esr128) {
    int16_t *buf_a = wk->pool;            /* 512 KB */
    int16_t *buf_b = wk->pool + 262144;   /* 256 KB */
    int16_t *buf_c = wk->pool + 393216;   /* 256 KB */
    int G = (int)m->vae_gn_groups;
    int16_t z_clamped[4 * 16 * 16];

    for (int i = 0; i < 4 * 16 * 16; i++) {
        int16_t v = z_in[i];
        if (v < -8192) v = -8192;
        else if (v > 8192) v = 8192;
        z_clamped[i] = v;
    }

    /* 16x16: 4 -> ch0 -> res0 */
    v3_conv(z_clamped, buf_a, 16, 16, &m->dec_in, wk->w_tmp, 0);
    v4_vae_resblock(buf_a, buf_b, buf_c, 16, 16, G, &m->dec_res[0], wk->w_tmp);

    /* 16->32 Bilinear 2x -> res1 (ch0 -> ch1) */
    v3_memcpy(buf_b, buf_a, (size_t)m->vae_ch[0] * 16 * 16 * sizeof(int16_t));
    v3_upsample2x_bilinear(buf_b, buf_a, (int)m->vae_ch[0], 16, 16);
    v4_vae_resblock(buf_a, buf_b, buf_c, 32, 32, G, &m->dec_res[1], wk->w_tmp);

    /* 32->64 Bilinear 2x -> res2 (ch1 -> ch2) */
    v3_memcpy(buf_b, buf_a, (size_t)m->vae_ch[1] * 32 * 32 * sizeof(int16_t));
    v3_upsample2x_bilinear(buf_b, buf_a, (int)m->vae_ch[1], 32, 32);
    v4_vae_resblock(buf_a, buf_b, buf_c, 64, 64, G, &m->dec_res[2], wk->w_tmp);

    /* Out head @ 64x64: GN + SiLU + dec_out -> clamp [-2048, 2048] */
    v3_groupnorm_inplace(buf_a, (int)m->vae_ch[2], 64 * 64, G, &m->dec_out_gn);
    v3_silu_inplace(buf_a, (int)m->vae_ch[2] * 64 * 64);

    int do_128 = (run_esr128 && (m->flags_v4 & 1u));
    int16_t *img64 = do_128 ? buf_c : out_rgb; /* buf_c is free now (256 KB >> 24 KB) */
    v3_conv(buf_a, img64, 64, 64, &m->dec_out, wk->w_tmp, 0);
    for (int i = 0; i < 3 * 64 * 64; i++) {
        if (img64[i] < -V3_Q11_ONE) img64[i] = -V3_Q11_ONE;
        else if (img64[i] > V3_Q11_ONE) img64[i] = V3_Q11_ONE;
    }
    if (!do_128) return 64;

    /* Optional 128x128 Late-PixelShuffle ESRGAN: esr_a(256KB) @ pool, esr_b(256KB) @ pool+131072,
     * out_rgb(96KB) @ pool+262144, img64(24KB) @ pool+393216 (zero overlap!) */
    int16_t *esr_a = wk->pool;
    int16_t *esr_b = wk->pool + 131072;
    v3_upsample2x_bilinear(img64, out_rgb, 3, 64, 64);
    v3_conv(img64, esr_a, 64, 64, &m->esr128[0], wk->w_tmp, 1);
    v3_conv(esr_a, esr_b, 64, 64, &m->esr128[1], wk->w_tmp, 2);
    v3_conv(esr_b, esr_a, 64, 64, &m->esr128[2], wk->w_tmp, 2);
    v3_conv(esr_a, esr_b, 64, 64, &m->esr128[3], wk->w_tmp, 2);
    v3_conv(esr_b, esr_a, 64, 64, &m->esr128[4], wk->w_tmp, 0);
    v3_pixel_shuffle_2x(esr_a, esr_b, 3, 64, 64);
    for (int i = 0; i < 3 * 128 * 128; i++) {
        int32_t v = (int32_t)out_rgb[i] + (int32_t)esr_b[i];
        if (v < -V3_Q11_ONE) v = -V3_Q11_ONE; else if (v > V3_Q11_ONE) v = V3_Q11_ONE;
        out_rgb[i] = (int16_t)v;
    }
    return 128;
}

#endif /* PERSIAN_V4_H */
