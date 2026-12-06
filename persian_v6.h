/*
 * PERSIAN386 v6 Pure-Integer MaskGIT 16x16 Transformer + f=8 VQGAN 128x128 Decoder
 * (shared by persian386.c and persian_wasm.c, depends on persian_v3.h, persian_v4.h, persian_v5.h)
 *
 * Format: PERSIAN.BIN version=6 (PERMANENTLY LOCKED #224/#228 byte-for-byte with persian/var_tokens.py)
 */

#ifndef PERSIAN_V6_H
#define PERSIAN_V6_H

#include "persian_v5.h"

#define V6_MAX_DEPTH  16
#define V6_MAX_STEPS  32
#define V6_MAX_TOKENS 256
#define V6_MAX_VOCAB  1024

typedef struct {
    const int16_t *norm1_gamma_q11; /* [d] */
    ConvV3         qkv_proj;        /* d -> 3*d, k=1 */
    ConvV3         o_proj;          /* d -> d, k=1 */
    const int16_t *norm2_gamma_q11; /* [d] */
    ConvV3         mlp_fc1;         /* d -> mlp_dim, k=1 */
    ConvV3         mlp_fc2;         /* mlp_dim -> d, k=1 */
} MaskBlockV6;

typedef struct {
    const int16_t *norm1_gamma_q11; /* [in_c] */
    ConvV3         conv1;           /* in_c -> out_c, k=3 */
    const int16_t *norm2_gamma_q11; /* [out_c] */
    ConvV3         conv2;           /* out_c -> out_c, k=3 */
    int            has_skip;
    ConvV3         skip_conv;       /* in_c -> out_c, k=1 */
} RMSResBlockV6;

typedef struct {
    uint32_t mask_steps;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t vocab_size;
    uint32_t code_dim;
    uint32_t d_model;
    uint32_t num_heads;
    uint32_t depth;
    uint32_t mlp_dim;
    uint32_t num_classes;
    uint32_t cfg_scale_q8;
    uint32_t temp_q8;
    uint32_t top_k;
    uint32_t vq_ch[4]; /* 128, 64, 32, 32 */
    uint32_t flags_v6;
    uint32_t out_res;  /* grid_h * 8 (128 for 16x16, 64 for 8x8) */

    uint32_t       unmask_counts[V6_MAX_STEPS];
    const int16_t *tok_emb_q11;      /* [(vocab_size+1) * d] */
    const int16_t *pos_emb_q11;      /* [d * N] channel-first */
    const int16_t *class_emb_q11;    /* [num_classes * d] */
    MaskBlockV6    blocks[V6_MAX_DEPTH];
    const int16_t *final_norm_gamma; /* [d] */
    ConvV3         lm_head;          /* d -> vocab_size, k=1 */

    const int16_t *codebook_q11;     /* [vocab_size * code_dim] */
    ConvV3         dec_in;           /* code_dim -> vq_ch[0], k=3 */
    RMSResBlockV6  dec_res[4];       /* 1x, 2x, 4x, 8x */
    const int16_t *out_norm_gamma;   /* [vq_ch[3]] */
    ConvV3         dec_out;          /* vq_ch[3] -> 3, k=3 */
} ModelV6;

typedef struct {
    int16_t *pool;
    int16_t *w_tmp;
    int32_t  tokens[V6_MAX_TOKENS];
    int32_t  preview[V6_MAX_TOKENS];
} WorkV6;

static int v6_parse_rms_res(
    const uint8_t **pp, const uint8_t *end,
    uint32_t in_c, uint32_t out_c, RMSResBlockV6 *rb
) {
    if (*pp + (size_t)in_c * 2 > end) return -1;
    rb->norm1_gamma_q11 = (const int16_t *)(*pp); *pp += (size_t)in_c * 2;
    if (v3_parse_conv(pp, end, &rb->conv1) != 0) return -2;
    if (*pp + (size_t)out_c * 2 > end) return -3;
    rb->norm2_gamma_q11 = (const int16_t *)(*pp); *pp += (size_t)out_c * 2;
    if (v3_parse_conv(pp, end, &rb->conv2) != 0) return -4;
    rb->has_skip = (in_c != out_c) ? 1 : 0;
    if (rb->has_skip && v3_parse_conv(pp, end, &rb->skip_conv) != 0) return -5;
    return 0;
}

static int v6_init_model(const uint8_t *buf, size_t len, ModelV6 *m) {
    if (len < 88) return -1;
    const uint8_t *p = buf + 8, *end = buf + len;
    if (v3_read_u32(p) != 6) return -2;
    p += 4;
    m->mask_steps   = v3_read_u32(p); p += 4;
    m->grid_h       = v3_read_u32(p); p += 4;
    m->grid_w       = v3_read_u32(p); p += 4;
    m->vocab_size   = v3_read_u32(p); p += 4;
    m->code_dim     = v3_read_u32(p); p += 4;
    m->d_model      = v3_read_u32(p); p += 4;
    m->num_heads    = v3_read_u32(p); p += 4;
    m->depth        = v3_read_u32(p); p += 4;
    m->mlp_dim      = v3_read_u32(p); p += 4;
    m->num_classes  = v3_read_u32(p); p += 4;
    m->cfg_scale_q8 = v3_read_u32(p); p += 4;
    m->temp_q8      = v3_read_u32(p); p += 4;
    m->top_k        = v3_read_u32(p); p += 4;
    m->vq_ch[0]     = v3_read_u32(p); p += 4;
    m->vq_ch[1]     = v3_read_u32(p); p += 4;
    m->vq_ch[2]     = v3_read_u32(p); p += 4;
    m->vq_ch[3]     = v3_read_u32(p); p += 4;
    p += 4; /* reserved 0 */
    m->flags_v6     = v3_read_u32(p); p += 4;

    if (m->num_classes == 0) m->num_classes = 3;
    if (m->temp_q8 == 0) m->temp_q8 = 256;
    m->out_res = m->grid_h * 8u;

    uint32_t N = m->grid_h * m->grid_w;
    if (m->mask_steps == 0 || m->mask_steps > V6_MAX_STEPS ||
        m->grid_h != m->grid_w || (m->grid_h != 8 && m->grid_h != 16) ||
        N > V6_MAX_TOKENS || m->vocab_size == 0 || m->vocab_size > V6_MAX_VOCAB ||
        m->code_dim == 0 || m->code_dim > 128 ||
        m->depth == 0 || m->depth > V6_MAX_DEPTH ||
        m->d_model == 0 || m->d_model > 256 || m->mlp_dim > 1024 ||
        m->num_heads == 0 || (m->d_model % m->num_heads) != 0) {
        return -3;
    }

    if (p + (size_t)m->mask_steps * 4 > end) return -4;
    for (uint32_t s = 0; s < m->mask_steps; s++) { m->unmask_counts[s] = v3_read_u32(p); p += 4; }

    size_t d = (size_t)m->d_model;
    size_t te_bytes = (size_t)(m->vocab_size + 1) * d * 2;
    size_t pe_bytes = d * (size_t)N * 2;
    size_t ce_bytes = (size_t)m->num_classes * d * 2;
    if (p + te_bytes + pe_bytes + ce_bytes > end) return -5;
    m->tok_emb_q11   = (const int16_t *)p; p += te_bytes;
    m->pos_emb_q11   = (const int16_t *)p; p += pe_bytes;
    m->class_emb_q11 = (const int16_t *)p; p += ce_bytes;

    for (uint32_t l = 0; l < m->depth; l++) {
        MaskBlockV6 *b = &m->blocks[l];
        if (p + d * 2 > end) return -6;
        b->norm1_gamma_q11 = (const int16_t *)p; p += d * 2;
        if (v3_parse_conv(&p, end, &b->qkv_proj) != 0) return -7;
        if (v3_parse_conv(&p, end, &b->o_proj) != 0) return -8;
        if (p + d * 2 > end) return -9;
        b->norm2_gamma_q11 = (const int16_t *)p; p += d * 2;
        if (v3_parse_conv(&p, end, &b->mlp_fc1) != 0) return -10;
        if (v3_parse_conv(&p, end, &b->mlp_fc2) != 0) return -11;
    }

    if (p + d * 2 > end) return -12;
    m->final_norm_gamma = (const int16_t *)p; p += d * 2;
    if (v3_parse_conv(&p, end, &m->lm_head) != 0) return -13;

    size_t cb_bytes = (size_t)m->vocab_size * m->code_dim * 2;
    if (p + cb_bytes > end) return -14;
    m->codebook_q11 = (const int16_t *)p; p += cb_bytes;
    if (v3_parse_conv(&p, end, &m->dec_in) != 0) return -15;
    if (v6_parse_rms_res(&p, end, m->vq_ch[0], m->vq_ch[0], &m->dec_res[0]) != 0) return -16;
    if (v6_parse_rms_res(&p, end, m->vq_ch[0], m->vq_ch[1], &m->dec_res[1]) != 0) return -17;
    if (v6_parse_rms_res(&p, end, m->vq_ch[1], m->vq_ch[2], &m->dec_res[2]) != 0) return -18;
    if (v6_parse_rms_res(&p, end, m->vq_ch[2], m->vq_ch[3], &m->dec_res[3]) != 0) return -19;
    if (p + (size_t)m->vq_ch[3] * 2 > end) return -20;
    m->out_norm_gamma = (const int16_t *)p; p += (size_t)m->vq_ch[3] * 2;
    if (v3_parse_conv(&p, end, &m->dec_out) != 0) return -21;
    return 0;
}

static void v6_transformer_forward(
    const ModelV6 *m, const WorkV6 *wk,
    const int32_t *ids, int cls_id, int16_t *logits_out
) {
    int d = (int)m->d_model;
    int nh = (int)m->num_heads;
    int dh = d / nh;
    int N = (int)(m->grid_h * m->grid_w);
    int mlp_dim = (int)m->mlp_dim;
    if (cls_id < 0 || (uint32_t)cls_id >= m->num_classes) cls_id = 1;

    size_t tok_el = (size_t)d * (size_t)N;
    int16_t *x_tok   = wk->pool;
    int16_t *h_tok   = x_tok + tok_el;
    int16_t *o_tok   = h_tok + tok_el;
    int16_t *big_buf = o_tok + tok_el;

    const int16_t *cemb = m->class_emb_q11 + cls_id * d;
    for (int n = 0; n < N; n++) {
        int id = ids[n];
        if (id < 0 || id > (int)m->vocab_size) id = (int)m->vocab_size;
        const int16_t *te = m->tok_emb_q11 + id * d;
        for (int c = 0; c < d; c++) {
            int32_t v = (int32_t)te[c] + (int32_t)cemb[c] + (int32_t)m->pos_emb_q11[c * N + n];
            if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
            x_tok[c * N + n] = (int16_t)v;
        }
    }

    for (uint32_t l = 0; l < m->depth; l++) {
        const MaskBlockV6 *b = &m->blocks[l];

        v5_rmsnorm(x_tok, h_tok, d, N, b->norm1_gamma_q11, NULL, NULL);
        v3_conv(h_tok, big_buf, 1, N, &b->qkv_proj, wk->w_tmp, 0);
        const int16_t *Q = big_buf;
        const int16_t *K = big_buf + d * N;
        const int16_t *V = big_buf + 2 * d * N;
        for (int hd = 0; hd < nh; hd++) {
            int c0 = hd * dh;
            for (int i = 0; i < N; i++) {
                int32_t scores[V6_MAX_TOKENS], w[V6_MAX_TOKENS];
                int32_t max_s = -2147483647, sum_w = 0;
                for (int j = 0; j < N; j++) {
                    int64_t dot = 0;
                    for (int k = 0; k < dh; k++) dot += (int64_t)Q[(c0 + k) * N + i] * (int64_t)K[(c0 + k) * N + j];
                    if (dh == 64) scores[j] = (int32_t)(dot >> 14);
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
        for (int i = 0; i < d * N; i++) {
            int32_t v = (int32_t)x_tok[i] + (int32_t)o_tok[i];
            if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
            x_tok[i] = (int16_t)v;
        }

        v5_rmsnorm(x_tok, h_tok, d, N, b->norm2_gamma_q11, NULL, NULL);
        v3_conv(h_tok, big_buf, 1, N, &b->mlp_fc1, wk->w_tmp, 0);
        for (int i = 0; i < mlp_dim * N; i++) big_buf[i] = v4_gelu_q11(big_buf[i]);
        v3_conv(big_buf, o_tok, 1, N, &b->mlp_fc2, wk->w_tmp, 0);
        for (int i = 0; i < d * N; i++) {
            int32_t v = (int32_t)x_tok[i] + (int32_t)o_tok[i];
            if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
            x_tok[i] = (int16_t)v;
        }
    }

    v5_rmsnorm(x_tok, h_tok, d, N, m->final_norm_gamma, NULL, NULL);
    v3_conv(h_tok, logits_out, 1, N, &m->lm_head, wk->w_tmp, 0);
}

static void v6_reset_tokens(const ModelV6 *m, WorkV6 *wk) {
    int N = (int)(m->grid_h * m->grid_w);
    for (int i = 0; i < N; i++) {
        wk->tokens[i] = (int32_t)m->vocab_size;
        wk->preview[i] = (int32_t)m->vocab_size;
    }
}

static void v6_maskgit_step(
    const ModelV6 *m, WorkV6 *wk, uint32_t s, int cls_id, uint32_t (*rng_u32)(void)
) {
    int N = (int)(m->grid_h * m->grid_w);
    int V = (int)m->vocab_size;
    int top_k = (int)m->top_k;
    if (top_k <= 0 || top_k > V) top_k = V;

    int16_t *logits_c = wk->pool + 393216;
    int16_t *logits_u = wk->pool + 147456;

    int32_t cfg_s = (int32_t)m->cfg_scale_q8;
    if (cfg_s > 256 && m->mask_steps > 1) {
        cfg_s = 256 + (int32_t)(((int64_t)(cfg_s - 256) * (int64_t)s) / (int64_t)(m->mask_steps - 1));
    }

    v6_transformer_forward(m, wk, wk->tokens, cls_id, logits_c);
    if (cfg_s > 256) {
        v6_transformer_forward(m, wk, wk->tokens, 2, logits_u);
        for (int i = 0; i < V * N; i++) {
            int32_t lu = logits_u[i], lc = logits_c[i];
            int32_t v = lu + ((cfg_s * (lc - lu) + 128) >> 8);
            if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
            logits_c[i] = (int16_t)v;
        }
    }

    int32_t cand_id[V6_MAX_TOKENS];
    int32_t cand_score[V6_MAX_TOKENS];
    int32_t is_masked[V6_MAX_TOKENS];
    int n_masked = 0;

    int32_t noise_scale = (m->mask_steps > 1)
        ? (int32_t)(((int64_t)m->temp_q8 * (int64_t)(m->mask_steps - 1 - s)) / (int64_t)(m->mask_steps - 1))
        : 0;

    for (int n = 0; n < N; n++) {
        if (wk->tokens[n] < V) {
            is_masked[n] = 0;
            wk->preview[n] = wk->tokens[n];
            cand_id[n] = wk->tokens[n];
            cand_score[n] = -2147483647;
            continue;
        }
        is_masked[n] = 1;
        n_masked++;

        int32_t top_val[64], top_idx[64];
        int tk = (top_k > 64) ? 64 : top_k;
        if (tk < 1) tk = 1;
        for (int k = 0; k < tk; k++) { top_val[k] = -2147483647; top_idx[k] = 0; }
        for (int v = 0; v < V; v++) {
            int32_t lv = ((int32_t)logits_c[v * N + n] * 256) / (int32_t)m->temp_q8;
            if (lv > top_val[tk - 1]) {
                int j = tk - 1;
                while (j > 0 && lv > top_val[j - 1]) {
                    top_val[j] = top_val[j - 1];
                    top_idx[j] = top_idx[j - 1];
                    j--;
                }
                top_val[j] = lv;
                top_idx[j] = v;
            }
        }

        int32_t max_l = top_val[0];
        int32_t w[64], sum_w = 0;
        for (int k = 0; k < tk; k++) {
            int32_t diff = (max_l - top_val[k]) >> 6;
            w[k] = (diff >= 256) ? 0 : (int32_t)V3_EXP_LUT[diff];
            sum_w += w[k];
        }
        if (sum_w <= 0) { w[0] = 256; sum_w = 256; }

        int32_t r = (int32_t)(rng_u32() % (uint32_t)sum_w);
        int chosen_k = 0, acc = 0;
        for (int k = 0; k < tk; k++) {
            acc += w[k];
            if (r < acc) { chosen_k = k; break; }
        }
        cand_id[n] = top_idx[chosen_k];
        wk->preview[n] = top_idx[chosen_k];

        int32_t conf = top_val[chosen_k] - max_l;
        int32_t prob_q12 = (w[chosen_k] << 12) / sum_w;
        int32_t jitter = (int32_t)(rng_u32() & 0xFFFu) - 2048;
        cand_score[n] = prob_q12 + (conf >> 2) + ((jitter * noise_scale) >> 8);
    }

    int to_unmask = (int)m->unmask_counts[s];
    if (s == m->mask_steps - 1 || to_unmask > n_masked) to_unmask = n_masked;

    for (int u = 0; u < to_unmask; u++) {
        int best_n = -1;
        int32_t best_sc = -2147483647;
        for (int n = 0; n < N; n++) {
            if (is_masked[n] && cand_score[n] > best_sc) {
                best_sc = cand_score[n];
                best_n = n;
            }
        }
        if (best_n < 0) break;
        wk->tokens[best_n] = cand_id[best_n];
        is_masked[best_n] = 0;
    }
}

static void v6_rms_resblock(
    int16_t *buf_a, int16_t *buf_b, int16_t *buf_c,
    int H, int W, const RMSResBlockV6 *rb, int16_t *w_tmp
) {
    int ic = (int)rb->conv1.in_c, oc = (int)rb->conv1.out_c, hw = H * W;
    if (rb->has_skip) v3_conv(buf_a, buf_c, H, W, &rb->skip_conv, w_tmp, 0);
    else v3_memcpy(buf_c, buf_a, (size_t)oc * hw * sizeof(int16_t));

    v5_rmsnorm(buf_a, buf_a, ic, hw, rb->norm1_gamma_q11, NULL, NULL);
    v3_silu_inplace(buf_a, ic * hw);
    v3_conv(buf_a, buf_b, H, W, &rb->conv1, w_tmp, 0);

    v5_rmsnorm(buf_b, buf_b, oc, hw, rb->norm2_gamma_q11, NULL, NULL);
    v3_silu_inplace(buf_b, oc * hw);
    v3_conv(buf_b, buf_a, H, W, &rb->conv2, w_tmp, 0);

    for (int i = 0; i < oc * hw; i++) {
        int32_t v = (int32_t)buf_a[i] + (int32_t)buf_c[i];
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        buf_a[i] = (int16_t)v;
    }
}

static int v6_vqgan_decode(
    const ModelV6 *m, const WorkV6 *wk, const int32_t *ids, int16_t *out_rgb
) {
    int16_t *buf_a = wk->pool;
    int16_t *buf_b = wk->pool + 262144;
    int16_t *buf_c = wk->pool + 393216;
    int cd = (int)m->code_dim;
    int H = (int)m->grid_h, W = (int)m->grid_w, N = H * W;

    for (int n = 0; n < N; n++) {
        int id = ids[n];
        if (id < 0 || id >= (int)m->vocab_size) {
            for (int c = 0; c < cd; c++) buf_b[c * N + n] = 0;
        } else {
            const int16_t *emb = m->codebook_q11 + id * cd;
            for (int c = 0; c < cd; c++) buf_b[c * N + n] = emb[c];
        }
    }

    v3_conv(buf_b, buf_a, H, W, &m->dec_in, wk->w_tmp, 0);
    v6_rms_resblock(buf_a, buf_b, buf_c, H, W, &m->dec_res[0], wk->w_tmp);

    v3_memcpy(buf_b, buf_a, (size_t)m->vq_ch[0] * H * W * sizeof(int16_t));
    v3_upsample2x_bilinear(buf_b, buf_a, (int)m->vq_ch[0], H, W);
    H <<= 1; W <<= 1;
    v6_rms_resblock(buf_a, buf_b, buf_c, H, W, &m->dec_res[1], wk->w_tmp);

    v3_memcpy(buf_b, buf_a, (size_t)m->vq_ch[1] * H * W * sizeof(int16_t));
    v3_upsample2x_bilinear(buf_b, buf_a, (int)m->vq_ch[1], H, W);
    H <<= 1; W <<= 1;
    v6_rms_resblock(buf_a, buf_b, buf_c, H, W, &m->dec_res[2], wk->w_tmp);

    int out_res = H << 1;
    if (out_res <= 64) {
        v3_memcpy(buf_b, buf_a, (size_t)m->vq_ch[2] * H * W * sizeof(int16_t));
        v3_upsample2x_bilinear(buf_b, buf_a, (int)m->vq_ch[2], H, W);
        v6_rms_resblock(buf_a, buf_b, buf_c, out_res, out_res, &m->dec_res[3], wk->w_tmp);
        v5_rmsnorm(buf_a, buf_a, (int)m->vq_ch[3], out_res * out_res, m->out_norm_gamma, NULL, NULL);
        v3_silu_inplace(buf_a, (int)m->vq_ch[3] * out_res * out_res);
        v3_conv(buf_a, out_rgb, out_res, out_res, &m->dec_out, wk->w_tmp, 0);
    } else {
        uint32_t ic = m->vq_ch[2], oc = m->vq_ch[3];
        uint32_t max_c = (ic > oc) ? ic : oc;
        size_t src_el = (size_t)ic * 64 * 64;
        size_t avail_el = 524288u - src_el;
        int halo = 3;
        int max_sh = (int)(avail_el / ((size_t)(max_c + 2 * oc) * 128u));
        int strip_h = max_sh - 2 * halo;
        if (strip_h < 1) strip_h = 1;
        if (strip_h > 16) strip_h = 16;
        const int16_t *src64 = wk->pool;

        for (int y0 = 0; y0 < 128; y0 += strip_h) {
            int y1 = y0 + strip_h; if (y1 > 128) y1 = 128;
            int sy0 = y0 - halo; if (sy0 < 0) sy0 = 0;
            int sy1 = y1 + halo; if (sy1 > 128) sy1 = 128;
            int sh = sy1 - sy0;
            int16_t *sa = wk->pool + src_el;
            int16_t *sb = sa + (size_t)max_c * sh * 128;
            int16_t *sc = sb + (size_t)oc * sh * 128;

            v5_upsample2x_bilinear_strip(src64, sa, (int)ic, 64, 64, sy0, sy1);
            v6_rms_resblock(sa, sb, sc, sh, 128, &m->dec_res[3], wk->w_tmp);
            v5_rmsnorm(sa, sa, (int)oc, sh * 128, m->out_norm_gamma, NULL, NULL);
            v3_silu_inplace(sa, (int)oc * sh * 128);
            v3_conv(sa, sb, sh, 128, &m->dec_out, wk->w_tmp, 0);

            int valid_off = y0 - sy0, valid_h = y1 - y0;
            for (int c = 0; c < 3; c++) {
                v3_memcpy(out_rgb + c * 16384 + y0 * 128,
                          sb + c * sh * 128 + valid_off * 128,
                          (size_t)valid_h * 128 * sizeof(int16_t));
            }
        }
    }

    int total_px = 3 * out_res * out_res;
    for (int i = 0; i < total_px; i++) {
        if (out_rgb[i] < -V3_Q11_ONE) out_rgb[i] = -V3_Q11_ONE;
        else if (out_rgb[i] > V3_Q11_ONE) out_rgb[i] = V3_Q11_ONE;
    }
    return out_res;
}

#endif /* PERSIAN_V6_H */
