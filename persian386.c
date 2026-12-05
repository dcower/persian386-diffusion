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
#define MAX_STEPS  32
#define NUM_LAYERS 11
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
    uint32_t  ddim_steps;
    DDIMStep  sched[MAX_STEPS];
    ConvLayer layers[NUM_LAYERS];
} Model;

/* Static activation buffers (~230 KB total, well inside 8MB RAM) */
static int16_t buf_x[3 * 32 * 32];        /* Current noisy image (Q8.8) */
static int16_t buf_eps[3 * 32 * 32];      /* Predicted noise (Q8.8) */
static int16_t buf_s1[16 * 32 * 32];      /* Skip 1: 32 KB */
static int16_t buf_s2[32 * 16 * 16];      /* Skip 2: 16 KB */
static int16_t buf_a[96 * 16 * 16];       /* Scratch A: 48 KB (also holds 48*32*32=96KB? wait: 48*32*32=49152 > 24576!) */
static int16_t buf_b[48 * 32 * 32];       /* Scratch B: 96 KB */

/* ============================================================
 * Pure-Integer Gaussian PRNG (xorshift32 + Irwin-Hall n=12)
 * Sum of 12 uniforms on [-128, 127] has mean 0, std = 256 (1.0 in Q8.8)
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
    int32_t sum = 0;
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
    if (m->ddim_steps > MAX_STEPS || num_layers != NUM_LAYERS) {
        fprintf(stderr, "Error: unsupported model config\n");
        fclose(f);
        return -1;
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
            size_t tb_cnt = (size_t)m->ddim_steps * l->out_c;
            l->time_bias = (int16_t *)malloc(tb_cnt * sizeof(int16_t));
            if (!l->time_bias || fread(l->time_bias, 2, tb_cnt, f) != tb_cnt) {
                fclose(f);
                return -1;
            }
        } else {
            l->time_bias = NULL;
        }
    }
    fclose(f);
    return 0;
}

static void free_model(Model *m) {
    int i;
    for (i = 0; i < NUM_LAYERS; i++) {
        free(m->layers[i].scale_q16);
        free(m->layers[i].weights);
        free(m->layers[i].bias);
        free(m->layers[i].time_bias);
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
    int step_idx
) {
    int oc, ic, y, x, ky, kx;
    int in_c = (int)l->in_c;
    int out_c = (int)l->out_c;
    int hw = H * W;

    for (oc = 0; oc < out_c; oc++) {
        int32_t scale = l->scale_q16[oc];
        int32_t bias = l->bias[oc];
        if (l->has_time) {
            bias += (int32_t)l->time_bias[step_idx * out_c + oc];
        }
        const int8_t *w_oc = l->weights + (size_t)oc * in_c * 9;
        int16_t *out_oc = out + oc * hw;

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
                /* Rescale to Q8.8 using 64-bit intermediate (once per pixel) */
                int32_t val = (int32_t)(((int64_t)acc * (int64_t)scale) >> 16) + bias;
                if (l->has_relu6) {
                    if (val < 0) val = 0;
                    else if (val > RELU6_MAX) val = RELU6_MAX;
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

/* ============================================================
 * U-Net Forward Pass (Pure Fixed-Point)
 * ============================================================ */
static void unet_forward(const Model *m, const int16_t *x_in, int16_t *eps_out, int step) {
    /* Encoder level 1 (32x32): 3 -> 16 -> 16 (s1) */
    conv3x3_int8(x_in,  buf_b,  32, 32, &m->layers[0], step);
    conv3x3_int8(buf_b, buf_s1, 32, 32, &m->layers[1], step);
    avgpool2x2(buf_s1, buf_a, 16, 32, 32);

    /* Encoder level 2 (16x16): 16 -> 32 -> 32 (s2) */
    conv3x3_int8(buf_a, buf_b,  16, 16, &m->layers[2], step);
    conv3x3_int8(buf_b, buf_s2, 16, 16, &m->layers[3], step);
    avgpool2x2(buf_s2, buf_a, 32, 16, 16);

    /* Bottleneck (8x8): 32 -> 64 -> 64 */
    conv3x3_int8(buf_a, buf_b, 8, 8, &m->layers[4], step);
    conv3x3_int8(buf_b, buf_a, 8, 8, &m->layers[5], step);

    /* Decoder level 2 (16x16): upsample(64) + concat(s2:32) = 96 -> 32 -> 32 */
    upsample2x_nearest(buf_a, buf_b, 64, 8, 8);
    memcpy(buf_b + 64 * 16 * 16, buf_s2, 32 * 16 * 16 * sizeof(int16_t));
    conv3x3_int8(buf_b, buf_a, 16, 16, &m->layers[6], step);
    conv3x3_int8(buf_a, buf_b, 16, 16, &m->layers[7], step);

    /* Decoder level 1 (32x32): upsample(32) + concat(s1:16) = 48 -> 16 -> 16 */
    memcpy(buf_a, buf_b, 32 * 16 * 16 * sizeof(int16_t));
    upsample2x_nearest(buf_a, buf_b, 32, 16, 16);
    memcpy(buf_b + 32 * 32 * 32, buf_s1, 16 * 32 * 32 * sizeof(int16_t));
    conv3x3_int8(buf_b, buf_a, 32, 32, &m->layers[8], step);
    conv3x3_int8(buf_a, buf_b, 32, 32, &m->layers[9], step);

    /* Output conv (32x32): 16 -> 3 */
    conv3x3_int8(buf_b, eps_out, 32, 32, &m->layers[10], step);
}

/* ============================================================
 * DDIM Deterministic Step (Pure Fixed-Point)
 * ============================================================ */
static void ddim_step(int16_t *x, const int16_t *eps, const DDIMStep *s, int is_last) {
    int i;
    for (i = 0; i < 3 * 32 * 32; i++) {
        int32_t xv = (int32_t)x[i];
        int32_t ev = (int32_t)eps[i];
        /* x0 = (x - sqrt(1 - a_t) * eps) / sqrt(a_t) */
        int32_t num = xv - (int32_t)(((int64_t)s->sqrt_om_a_t * ev) >> 16);
        int32_t x0  = (int32_t)(((int64_t)num * s->inv_sqrt_a_t) >> 16);
        if (x0 < -Q8_ONE) x0 = -Q8_ONE;
        else if (x0 > Q8_ONE) x0 = Q8_ONE;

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

static void vga_present(const int16_t *x_q88) {
    int y, x, dy, dx;
    int ox = (320 - 192) / 2; /* Centered 6x zoom (192x192) */
    int oy = (200 - 192) / 2;
    for (y = 0; y < 32; y++) {
        for (x = 0; x < 32; x++) {
            int r = ((int)x_q88[0 * 1024 + y * 32 + x] + 256) * 5 / 512;
            int g = ((int)x_q88[1 * 1024 + y * 32 + x] + 256) * 5 / 512;
            int b = ((int)x_q88[2 * 1024 + y * 32 + x] + 256) * 5 / 512;
            uint8_t col;
            if (r < 0) r = 0; else if (r > 5) r = 5;
            if (g < 0) g = 0; else if (g > 5) g = 5;
            if (b < 0) b = 0; else if (b > 5) b = 5;
            col = (uint8_t)(r * 36 + g * 6 + b);
            for (dy = 0; dy < 6; dy++) {
                uint8_t *row = vga_mem + (oy + y * 6 + dy) * 320 + ox + x * 6;
                for (dx = 0; dx < 6; dx++) row[dx] = col;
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
 * 24-bit BMP Writer (CAT.BMP)
 * ============================================================ */
static int save_bmp(const char *path, const int16_t *x_q88) {
    FILE *f = fopen(path, "wb");
    uint8_t hdr[54];
    int y, x;
    uint32_t data_size = 32 * 32 * 3;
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
    hdr[18] = 32; /* width */
    hdr[22] = 32; /* height */
    hdr[26] = 1;  /* planes */
    hdr[28] = 24; /* bpp */
    hdr[34] = (uint8_t)(data_size & 0xFF);
    hdr[35] = (uint8_t)((data_size >> 8) & 0xFF);
    fwrite(hdr, 1, 54, f);

    for (y = 31; y >= 0; y--) {
        for (x = 0; x < 32; x++) {
            int r = ((int)x_q88[0 * 1024 + y * 32 + x] + 256) >> 1;
            int g = ((int)x_q88[1 * 1024 + y * 32 + x] + 256) >> 1;
            int b = ((int)x_q88[2 * 1024 + y * 32 + x] + 256) >> 1;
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

int main(int argc, char **argv) {
    Model model;
    uint32_t seed = 42;
    const char *weights_path = "PERSIAN.BIN";
    const char *out_path = "CAT.BMP";
    uint32_t i, s;

    if (argc >= 2) seed = (uint32_t)strtoul(argv[1], NULL, 10);
    if (argc >= 3) out_path = argv[2];
    if (argc >= 4) weights_path = argv[3];

    if (load_model(weights_path, &model) != 0) {
        return 1;
    }

    rng_state = seed ? seed : 1u;
    for (i = 0; i < 3 * 32 * 32; i++) {
        buf_x[i] = rand_gauss_q88();
    }

#if DOS_VGA
    vga_init();
    vga_present(buf_x);
#else
    printf("PERSIAN386: generating 32x32 Persian cat (seed=%u, %u DDIM steps)...\n",
           seed, model.ddim_steps);
#endif

    for (s = 0; s < model.ddim_steps; s++) {
        unet_forward(&model, buf_x, buf_eps, (int)s);
        ddim_step(buf_x, buf_eps, &model.sched[s], (s == model.ddim_steps - 1));
#if DOS_VGA
        vga_present(buf_x);
#endif
    }

    save_bmp(out_path, buf_x);

#if DOS_VGA
    getch();
    vga_close();
#endif

    printf("Saved %s\n", out_path);
    free_model(&model);
    return 0;
}
