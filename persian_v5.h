/*
 * PERSIAN386 v5 Pure-Integer Single-Pass 128x128 R3GAN / StyleGAN2-ADA Engine
 * (shared by persian386.c and persian_wasm.c, depends on persian_v3.h & persian_v4.h)
 *
 * Format: PERSIAN.BIN version=5 (PERMANENTLY LOCKED #224/#228 byte-for-byte with persian/stylegan386.py)
 */

#ifndef PERSIAN_V5_H
#define PERSIAN_V5_H

#include "persian_v4.h"

#define V5_MAX_MAP_LAYERS 8
#define V5_MAX_STAGES     6
#define V5_MAX_BLKS       4

typedef struct {
    const int16_t *norm1_gamma_q11; /* [c] */
    ConvV3         conv1;           /* c -> c, k=3 */
    const int16_t *norm2_gamma_q11; /* [c] */
    ConvV3         ada_proj;        /* w_dim -> 2*c [shift, scale], k=1 */
    ConvV3         conv2;           /* c -> c, k=3 */
} StyleResBlockV5;

typedef struct {
    uint32_t z_dim;
    uint32_t w_dim;
    uint32_t map_layers;
    uint32_t num_classes;
    uint32_t n_stages;
    uint32_t ch[V5_MAX_STAGES];
    uint32_t blk_cnt[V5_MAX_STAGES];
    uint32_t trunc_psi_q8;
    uint32_t flags_v5;
    uint32_t out_res; /* 4 << (n_stages - 1) */

    const int16_t  *class_emb_q11; /* [num_classes * w_dim] */
    const int16_t  *w_avg_q11;     /* [w_dim] */
    ConvV3          map_fc[V5_MAX_MAP_LAYERS];

    const int16_t  *const_4x4_q11; /* [ch[0] * 16] */
    int             has_up_proj[V5_MAX_STAGES];
    ConvV3          up_proj[V5_MAX_STAGES]; /* ch[s-1] -> ch[s], k=1 */
    StyleResBlockV5 blocks[V5_MAX_STAGES][V5_MAX_BLKS];
    const int16_t  *out_norm_gamma_q11;     /* [ch[n_stages - 1]] */
    ConvV3          to_rgb;                 /* ch[last] -> 3, k=3 INT16 */
} ModelV5;

typedef struct {
    int16_t *pool;  /* 1024 KB = 524288 int16 */
    int16_t *z;     /* up to 256 int16 */
    int16_t *w_tmp; /* 12 KB = 6144 int16 for NF4 unpack */
} WorkV5;

static int v5_parse_style_res(const uint8_t **pp, const uint8_t *end, uint32_t c, StyleResBlockV5 *rb) {
    if (*pp + (size_t)c * 2 > end) return -1;
    rb->norm1_gamma_q11 = (const int16_t *)(*pp); *pp += (size_t)c * 2;
    if (v3_parse_conv(pp, end, &rb->conv1) != 0) return -2;
    if (*pp + (size_t)c * 2 > end) return -3;
    rb->norm2_gamma_q11 = (const int16_t *)(*pp); *pp += (size_t)c * 2;
    if (v3_parse_conv(pp, end, &rb->ada_proj) != 0) return -4;
    if (v3_parse_conv(pp, end, &rb->conv2) != 0) return -5;
    return 0;
}

static int v5_init_model(const uint8_t *buf, size_t len, ModelV5 *m) {
    if (len < 72) return -1;
    const uint8_t *p = buf + 8, *end = buf + len;
    if (v3_read_u32(p) != 5) return -2;
    p += 4;
    m->z_dim       = v3_read_u32(p); p += 4;
    m->w_dim       = v3_read_u32(p); p += 4;
    m->map_layers  = v3_read_u32(p); p += 4;
    m->num_classes = v3_read_u32(p); p += 4;
    m->n_stages    = v3_read_u32(p); p += 4;
    for (int s = 0; s < V5_MAX_STAGES; s++) { m->ch[s] = v3_read_u32(p); p += 4; }
    uint32_t nibbles = v3_read_u32(p); p += 4;
    m->trunc_psi_q8  = v3_read_u32(p); p += 4;
    m->flags_v5      = v3_read_u32(p); p += 4;
    p += 4; /* reserved 0 */

    if (m->num_classes == 0) m->num_classes = 3;
    if (m->z_dim == 0 || m->z_dim > 256 || m->w_dim == 0 || m->w_dim > 512 ||
        m->map_layers == 0 || m->map_layers > V5_MAX_MAP_LAYERS ||
        m->n_stages == 0 || m->n_stages > V5_MAX_STAGES) {
        return -3;
    }
    m->out_res = 4u << (m->n_stages - 1u);
    for (uint32_t s = 0; s < m->n_stages; s++) {
        m->blk_cnt[s] = (nibbles <= 15u) ? nibbles : ((nibbles >> (4 * s)) & 0xFu);
        if (m->blk_cnt[s] == 0 || m->blk_cnt[s] > V5_MAX_BLKS || m->ch[s] == 0 || m->ch[s] > 512) return -4;
    }

    size_t ce_bytes = (size_t)m->num_classes * m->w_dim * 2;
    size_t wa_bytes = (size_t)m->w_dim * 2;
    if (p + ce_bytes + wa_bytes > end) return -5;
    m->class_emb_q11 = (const int16_t *)p; p += ce_bytes;
    m->w_avg_q11     = (const int16_t *)p; p += wa_bytes;

    for (uint32_t l = 0; l < m->map_layers; l++) {
        if (v3_parse_conv(&p, end, &m->map_fc[l]) != 0) return -6;
    }

    size_t c4_bytes = (size_t)m->ch[0] * 16 * 2;
    if (p + c4_bytes > end) return -7;
    m->const_4x4_q11 = (const int16_t *)p; p += c4_bytes;

    for (uint32_t s = 0; s < m->n_stages; s++) {
        m->has_up_proj[s] = (s > 0 && m->ch[s - 1] != m->ch[s]) ? 1 : 0;
        if (m->has_up_proj[s]) {
            if (v3_parse_conv(&p, end, &m->up_proj[s]) != 0) return -8;
        }
        for (uint32_t b = 0; b < m->blk_cnt[s]; b++) {
            if (v5_parse_style_res(&p, end, m->ch[s], &m->blocks[s][b]) != 0) return -10;
        }
    }

    uint32_t ch_last = m->ch[m->n_stages - 1];
    if (p + (size_t)ch_last * 2 > end) return -11;
    m->out_norm_gamma_q11 = (const int16_t *)p; p += (size_t)ch_last * 2;
    if (v3_parse_conv(&p, end, &m->to_rgb) != 0) return -12;
    return 0;
}

static void v5_rmsnorm(
    const int16_t *x, int16_t *out, int C, int hw,
    const int16_t *gamma, const int16_t *shift, const int16_t *scale
) {
    for (int n = 0; n < hw; n++) {
        uint64_t sq_sum = 0;
        for (int c = 0; c < C; c++) {
            int64_t v = (int64_t)x[c * hw + n];
            sq_sum += (uint64_t)(v * v);
        }
        uint64_t ms_q22 = sq_sum / (uint64_t)C;
        uint32_t rms_q17 = v3_isqrt64((ms_q22 + 42u) << 12);
        if (rms_q17 == 0) rms_q17 = 1;
        uint32_t inv_rms_q16 = (uint32_t)(((uint64_t)1 << 33) / rms_q17);
        for (int c = 0; c < C; c++) {
            int64_t m_g = ((int64_t)inv_rms_q16 * (int64_t)gamma[c] + 1024) >> 11;
            int64_t xn  = ((int64_t)x[c * hw + n] * m_g + 32768) >> 16; /* Q4.11 */
            if (scale && shift) {
                xn = (((int64_t)(V3_Q11_ONE + (int32_t)scale[c]) * xn + 1024) >> 11) + (int32_t)shift[c];
            }
            if (xn < -32768) xn = -32768; else if (xn > 32767) xn = 32767;
            out[c * hw + n] = (int16_t)xn;
        }
    }
}

static void v5_upsample2x_bilinear_strip(
    const int16_t *in, int16_t *out, int C, int H_in, int W_in, int oy0, int oy1
) {
    int W2 = W_in << 1;
    int hw_in = H_in * W_in;
    int sh = oy1 - oy0;
    int hw_out = sh * W2;
    for (int c = 0; c < C; c++) {
        const int16_t *src = in + c * hw_in;
        int16_t *dst = out + c * hw_out;
        for (int oy = oy0; oy < oy1; oy++) {
            int y0 = oy >> 1;
            int y1 = (oy & 1) ? (y0 + 1) : (y0 - 1);
            if (y1 < 0) y1 = 0; else if (y1 >= H_in) y1 = H_in - 1;
            const int16_t *r0 = src + y0 * W_in;
            const int16_t *r1 = src + y1 * W_in;
            int16_t *drow = dst + (oy - oy0) * W2;
            for (int ox = 0; ox < W2; ox++) {
                int x0 = ox >> 1;
                int x1 = (ox & 1) ? (x0 + 1) : (x0 - 1);
                if (x1 < 0) x1 = 0; else if (x1 >= W_in) x1 = W_in - 1;
                int32_t v = 9 * (int32_t)r0[x0] + 3 * (int32_t)r0[x1]
                          + 3 * (int32_t)r1[x0] +     (int32_t)r1[x1] + 8;
                drow[ox] = (int16_t)(v >> 4);
            }
        }
    }
}

static void v5_style_resblock(
    int16_t *buf_a, int16_t *buf_b, int16_t *buf_c,
    int H, int W, const StyleResBlockV5 *rb,
    const int16_t *w_silu, int16_t *w_tmp
) {
    int c = (int)rb->conv1.out_c;
    int hw = H * W;
    int16_t st[1024];

    v3_memcpy(buf_c, buf_a, (size_t)c * hw * sizeof(int16_t));
    v5_rmsnorm(buf_a, buf_a, c, hw, rb->norm1_gamma_q11, NULL, NULL);
    v3_silu_inplace(buf_a, c * hw);
    v3_conv(buf_a, buf_b, H, W, &rb->conv1, w_tmp, 0);

    v3_conv(w_silu, st, 1, 1, &rb->ada_proj, w_tmp, 0);
    v5_rmsnorm(buf_b, buf_b, c, hw, rb->norm2_gamma_q11, st, st + c);
    v3_silu_inplace(buf_b, c * hw);
    v3_conv(buf_b, buf_a, H, W, &rb->conv2, w_tmp, 0);

    for (int i = 0; i < c * hw; i++) {
        int32_t v = (int32_t)buf_a[i] + (int32_t)buf_c[i];
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        buf_a[i] = (int16_t)v;
    }
}

static int v5_generate(
    const ModelV5 *m, const WorkV5 *wk,
    const int16_t *z_in, int cls_id, int16_t *out_rgb
) {
    int16_t w_a[512], w_b[512], w_silu[512];
    int wd = (int)m->w_dim;
    if (cls_id < 0 || (uint32_t)cls_id >= m->num_classes) cls_id = 1;

    v3_conv(z_in, w_a, 1, 1, &m->map_fc[0], wk->w_tmp, 0);
    const int16_t *cemb = m->class_emb_q11 + cls_id * wd;
    for (int i = 0; i < wd; i++) {
        int32_t v = (int32_t)w_a[i] + (int32_t)cemb[i];
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        w_a[i] = (int16_t)v;
    }
    int16_t *w_cur = w_a, *w_nxt = w_b;
    for (uint32_t l = 1; l < m->map_layers; l++) {
        v3_silu_inplace(w_cur, wd);
        v3_conv(w_cur, w_nxt, 1, 1, &m->map_fc[l], wk->w_tmp, 0);
        int16_t *t = w_cur; w_cur = w_nxt; w_nxt = t;
    }
    int32_t psi = (int32_t)m->trunc_psi_q8;
    for (int i = 0; i < wd; i++) {
        int32_t wa = (int32_t)m->w_avg_q11[i];
        int32_t v  = wa + ((psi * ((int32_t)w_cur[i] - wa) + 128) >> 8);
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        w_silu[i] = v3_silu_q11(v);
    }

    int16_t *buf_a = wk->pool;
    int16_t *buf_b = wk->pool + 262144;
    int16_t *buf_c = wk->pool + 393216;

    int H = 4, W = 4;
    v3_memcpy(buf_a, m->const_4x4_q11, (size_t)m->ch[0] * 16 * sizeof(int16_t));

    for (uint32_t s = 0; s < m->n_stages; s++) {
        int res = 4 << s;
        int is_last = (s == m->n_stages - 1);
        uint32_t cur_c = m->ch[s];

        if (s > 0 && m->has_up_proj[s]) {
            v3_conv(buf_a, buf_b, H, W, &m->up_proj[s], wk->w_tmp, 0);
            v3_memcpy(buf_a, buf_b, (size_t)cur_c * H * W * sizeof(int16_t));
        }

        if (res <= 32) {
            if (s > 0) {
                v3_memcpy(buf_b, buf_a, (size_t)cur_c * H * W * sizeof(int16_t));
                v3_upsample2x_bilinear(buf_b, buf_a, (int)cur_c, H, W);
                H = res; W = res;
            }
            for (uint32_t b = 0; b < m->blk_cnt[s]; b++) {
                v5_style_resblock(buf_a, buf_b, buf_c, H, W, &m->blocks[s][b], w_silu, wk->w_tmp);
            }
            if (is_last) {
                v5_rmsnorm(buf_a, buf_a, (int)cur_c, H * W, m->out_norm_gamma_q11, NULL, NULL);
                v3_silu_inplace(buf_a, (int)cur_c * H * W);
                v3_conv(buf_a, out_rgb, H, W, &m->to_rgb, wk->w_tmp, 0);
            }
        } else if (res == 64) {
            int halo = (int)(2 * m->blk_cnt[s] + (is_last ? 1u : 0u));
            int max_sh = (int)(196608u / (3u * cur_c * 64u));
            int strip_h = max_sh - 2 * halo;
            if (strip_h < 1) strip_h = 1;
            int16_t *src32 = wk->pool + 458752;
            v3_memcpy(src32, buf_a, (size_t)cur_c * 32 * 32 * sizeof(int16_t));
            int16_t *dst64 = wk->pool;

            for (int y0 = 0; y0 < 64; y0 += strip_h) {
                int y1 = y0 + strip_h; if (y1 > 64) y1 = 64;
                int sy0 = y0 - halo; if (sy0 < 0) sy0 = 0;
                int sy1 = y1 + halo; if (sy1 > 64) sy1 = 64;
                int sh = sy1 - sy0;
                size_t el = (size_t)cur_c * sh * 64;
                int16_t *sa = wk->pool + 262144;
                int16_t *sb = sa + el;
                int16_t *sc = sb + el;

                v5_upsample2x_bilinear_strip(src32, sa, (int)cur_c, 32, 32, sy0, sy1);
                for (uint32_t b = 0; b < m->blk_cnt[s]; b++) {
                    v5_style_resblock(sa, sb, sc, sh, 64, &m->blocks[s][b], w_silu, wk->w_tmp);
                }
                int valid_off = y0 - sy0, valid_h = y1 - y0;
                if (is_last) {
                    v5_rmsnorm(sa, sa, (int)cur_c, sh * 64, m->out_norm_gamma_q11, NULL, NULL);
                    v3_silu_inplace(sa, (int)cur_c * sh * 64);
                    v3_conv(sa, sb, sh, 64, &m->to_rgb, wk->w_tmp, 0);
                    for (int c = 0; c < 3; c++) {
                        v3_memcpy(out_rgb + c * 4096 + y0 * 64,
                                  sb + c * sh * 64 + valid_off * 64,
                                  (size_t)valid_h * 64 * sizeof(int16_t));
                    }
                } else {
                    for (uint32_t c = 0; c < cur_c; c++) {
                        v3_memcpy(dst64 + c * 4096 + y0 * 64,
                                  sa + c * sh * 64 + valid_off * 64,
                                  (size_t)valid_h * 64 * sizeof(int16_t));
                    }
                }
            }
            H = 64; W = 64;
        } else {
            int halo = (int)(2 * m->blk_cnt[s] + 1u);
            size_t src_el = (size_t)cur_c * 64 * 64;
            size_t avail_el = 524288u - src_el;
            int max_sh = (int)(avail_el / (3u * cur_c * 128u));
            int strip_h = max_sh - 2 * halo;
            if (strip_h < 1) strip_h = 1;
            if (strip_h > 16) strip_h = 16;
            const int16_t *src64 = wk->pool;

            for (int y0 = 0; y0 < 128; y0 += strip_h) {
                int y1 = y0 + strip_h; if (y1 > 128) y1 = 128;
                int sy0 = y0 - halo; if (sy0 < 0) sy0 = 0;
                int sy1 = y1 + halo; if (sy1 > 128) sy1 = 128;
                int sh = sy1 - sy0;
                size_t el = (size_t)cur_c * sh * 128;
                int16_t *sa = wk->pool + src_el;
                int16_t *sb = sa + el;
                int16_t *sc = sb + el;

                v5_upsample2x_bilinear_strip(src64, sa, (int)cur_c, 64, 64, sy0, sy1);
                for (uint32_t b = 0; b < m->blk_cnt[s]; b++) {
                    v5_style_resblock(sa, sb, sc, sh, 128, &m->blocks[s][b], w_silu, wk->w_tmp);
                }
                v5_rmsnorm(sa, sa, (int)cur_c, sh * 128, m->out_norm_gamma_q11, NULL, NULL);
                v3_silu_inplace(sa, (int)cur_c * sh * 128);
                v3_conv(sa, sb, sh, 128, &m->to_rgb, wk->w_tmp, 0);

                int valid_off = y0 - sy0, valid_h = y1 - y0;
                for (int c = 0; c < 3; c++) {
                    v3_memcpy(out_rgb + c * 16384 + y0 * 128,
                              sb + c * sh * 128 + valid_off * 128,
                              (size_t)valid_h * 128 * sizeof(int16_t));
                }
            }
            H = 128; W = 128;
        }
    }

    int total_px = 3 * (int)m->out_res * (int)m->out_res;
    for (int i = 0; i < total_px; i++) {
        if (out_rgb[i] < -V3_Q11_ONE) out_rgb[i] = -V3_Q11_ONE;
        else if (out_rgb[i] > V3_Q11_ONE) out_rgb[i] = V3_Q11_ONE;
    }
    return (int)m->out_res;
}

#endif /* PERSIAN_V5_H */
