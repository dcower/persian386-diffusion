> [!IMPORTANT]
> **This repository has moved to [`dcower/anachronisms`](https://github.com/dcower/anachronisms)!**
>
> - **Live Interactive Demo:** [https://dcower.com/anachronisms/386/image-gen/](https://dcower.com/anachronisms/386/image-gen/)
> - **Updated Source & Binaries:** [https://github.com/dcower/anachronisms/tree/main/386/image-gen](https://github.com/dcower/anachronisms/tree/main/386/image-gen)
> - **All Retro-ML Exhibits:** [https://dcower.com/anachronisms/](https://dcower.com/anachronisms/)
>
> This standalone repo is kept only as a redirect for older links.

# PERSIAN386 — Pure-Integer Image Generation for Intel 80386 / MS-DOS

Twenty-seven pure-integer generative models across **four paradigms** — Pixel Diffusion / Rectified Flow, Latent DiT, Single-Pass R3GAN, and MaskGIT + VQGAN — built to generate 32×32 to 128×128 RGB portraits of Persian cats on an **Intel 80386 CPU** (zero 80387 FPU, zero floats, zero runtime `malloc`) under **MS-DOS with 8 MB RAM**.

Live browser showcase (same C engine compiled to 97 KB WebAssembly): **https://dcower.github.io/persian386-diffusion/**

## Hardware Target & Resource Budget

| Resource | Target Limit | PERSIAN386 Usage (`v1` → `v27`) |
|---|---|---|
| CPU | Intel 80386 (32-bit, no FPU) | Pure integer C99 (`-march=i386 -mno-80387`, zero `float`/`double`) |
| OS & Display | MS-DOS + CWSDPMI | VGA Mode 13h (`320×200×256` adaptive 6-bit DAC) + 24-bit `CAT.BMP` |
| RAM | 8,192 KB | `450 KB` (`v1`) up to `6,839 KB` (`v17`) / `6,680 KB` (`v23` flagship) |
| Weights (`PERSIAN.BIN`) | Fits in RAM | `124.9 KB` (`v1`, 118K INT8) → `5.4–6.1 MB` (`v20–v27`, up to 9.8M params) |

## Four Paradigms in One Binary (`persian386.c`)

1. **Pixel Diffusion & Rectified Flow (`v1–v23, v25`)**: Starts from 3-level 32×32 INT8 DDIM U-Nets (`v1–v5`), adds CFG and integer 4×4/8×8 self-attention (`v6–v11`), 64×64 ESRGAN super-resolution (`v12–v19`), and peaks with 9.34M-parameter Space-to-Depth `NF4-blk36` Rectified Flow (`v20–v23, v25`) distilled to 8 Euler steps (`v23`, 0.42s native C, 3.27s WASM).
2. **Latent Diffusion Transformer (`v24`, `version=4`)**: 11-block pure-integer DiT (`N=64` tokens, `d=192`, 3-head MHSA, AdaLN-Single, GELU 513-LUT) denoising `16×16×4` bounded latents + 375 KB `f=4` GAN-VAE decoder.
3. **Single-Pass R3GAN / StyleGAN (`v26`, `version=5`)**: `z=128 → Mapping MLP → w=256` modulating 6 progressive Channel-RMSNorm StyleResBlock stages (`4²→128²`) with overlap strip-tiling inside a 1,024 KB pool. Fastest 128×128 inference (`0.17s` C, `0.95s` WASM) and sharpest fur (`lap=0.0154`), but suffered single-mode collapse (`0.07%` ResNet18 diversity).
4. **Discrete MaskGIT + `f=8` VQGAN (`v27`, `version=6`)**: 10-block INT8 bidirectional Transformer (`N=256` tokens, `K=512` EMA codebook with `512/512` active codes) doing 8 parallel cosine unmask rounds + 564 KB strip-tiled `f=8` VQGAN decoder (`1.35s` C, `2×2=0.979`).

## Zero-FPU Engineering Tricks

- **NF4-blk36 Packing (`4.22 bpp`)**: Packs two 4-bit normal-quantile indices per byte (`V3_NF4_Q12[16]`) with one shared scale byte per 36 weights (`4×3×3`), fitting 9.3M–9.5M parameters into ~5.7–6.0 MB.
- **Overlap Strip-Tiling**: Per-pixel Channel-RMSNorm (`v5`/`v6`) has no cross-pixel statistics, so `64×64` and `128×128` stages stream horizontal strips with convolution halos inside a fixed 1,024 KB activation pool with exact parity against full-frame inference.
- **Zero-Float Math Primitives**: Exact 64-bit integer square root (`isqrt64`) for GroupNorm/RMSNorm, 513-entry linear-interpolated SiLU/GELU LUTs, 256-entry `EXP_LUT` softmax (`round(256·exp(-k/32))`), algebraic BatchNorm folding, and `xorshift32` Irwin-Hall (`n=12`) Gaussian noise.
- **Adaptive 256-Color VGA DAC**: 8-level integer median-cut + 2×2 Bayer dithering programs all 256 6-bit Mode 13h DAC registers per generated cat.

## Hillclimbing Progress (`eval_metrics.py`)

Real Persian reference diversity (mean pairwise ResNet18 cosine distance): **`27.1%`** (`32²`), **`23.5%`** (aligned `64²`), **`20.1%`** (aligned `128²`).

| Iter | Paradigm / Architecture | `BIN` | RAM | 386 INT8 Sim / FID | Div (N=16 / 64) | Notes |
|---|---|---|---|---|---|---|
| **v1** | 3-Level U-Net (`16→32→64`, 8×8) | 124.9 KB | ~450 KB | 62.6% / 535.1 | 14.8% | Baseline INT8 pipeline; 8×8 bottleneck blurs faces |
| **v2** | 4-Level U-Net (`24→48→96→128`, 4×4) | 816.6 KB | ~1,201 KB | 68.8% / 449.2 | 22.1% | 15 Conv3x3 layers, 30-step DDIM; unaligned poses |
| **v3** | 4-Level U-Net + Aligned Faces + Min-SNR-5 | 816.6 KB | ~1,201 KB | 56.9% / 555.5 | 23.3% | Aligned head crops; first clear eyes, noses, ears |
| **v4** | Two-Stage Cat-Face Pretrain → Persian | 816.6 KB | ~1,201 KB | 63.2% / 503.9 | 24.8% | 1,181 multi-breed cat faces → Persian fine-tune |
| **v5** | Clamped Min-SNR + Unweighted MSE + BN Recal | 816.6 KB | ~1,201 KB | 72.3% / 427.4 | 19.7% | Fixed low-t grain; smoother fur |
| **v6** | Residual U-Net (`32→64→128→192`) + AFHQ + CFG | 1,590.4 KB | ~2,104 KB | 80.7% / 257.9 | 27.5% | 5.6K AFHQ cats + integer 2-class CFG (`w=1.5`) |
| **v7** | Mined AFHQ Persians + QAT + CFG (`w=2.5`) | 1,590.4 KB | ~2,104 KB | 83.2% / 261.1 | 23.8% | Top-250 mined AFHQ Persians + STE Q8.8 QAT |
| **v8** | Wide `48→96→160→256` Residual U-Net + CFG | 2,743.8 KB | ~3,494 KB | 82.3% / 270.4 | 24.2% | PyTorch `86.8% / 218.5`; 16/16 coherent faces |
| **v9** | Full STE INT8 Weight+Act QAT + CFG (`w=2.0`) | 2,743.8 KB | ~3,494 KB | 82.6% / 279.1 | 23.4% | Full weight+activation QAT |
| **v10** | Wide Residual U-Net + 4×4 Int Self-Attention | 2,811.3 KB | ~3,570 KB | 83.9% / 259.5 | 22.8% | Peak 32×32 INT8 Sim; symmetrical eyes/ears |
| **v11** | From-Scratch Co-Adapted 4×4 Attn + QAT | 2,811.3 KB | ~3,570 KB | 81.6% / 267.2 | 25.6% | Cleaner quantization scales |
| **v12** | 64×64 Pure-Integer 2× Super-Res (`flags=7`) | 2,841.1 KB | ~3,615 KB | 74.5% / 394.0 | 24.0% | First 64×64 output; 3× zoom VGA 13h |
| **v13** | 64×64 Full-QAT Super-Res (`flags=7`) | 2,841.1 KB | ~3,615 KB | 73.2% / 410.3 | 23.9% | Smooth but low HF detail (`lap=0.0050`) |
| **v14** | 64×64 Blind-Degradation SR (`flags=7`) | 2,841.1 KB | ~3,615 KB | 73.2% / 426.6 | 23.0% | Visible 2×2 upscaling grid (`ratio=1.331`) |
| **v15** | 8 MB Max-Memory (`64→128→224→352` + 64ch SR) | 5,399.5 KB | ~6,702 KB | 77.6% / 332.7 | 25.7% | Adaptive 256-color median-cut VGA DAC |
| **v16** | 8 MB + Q4.11 Activations (`flags=15`, 50 steps) | 5,445.9 KB | ~6,748 KB | 77.5% / 328.5 | 26.0% | 8× finer fixed-point activation precision |
| **v17** | 8 MB + 8×8 & 4×4 Attn + QAT (`flags=31`) | 5,505.2 KB | ~6,839 KB | 80.4% / 287.9 | 25.4% | Fixed PRNG + 8×8 decoder self-attention |
| **v18** | Cascaded 64×64 Cond Diffusion (`flags=59`) | 5,459.9 KB | ~6,794 KB | 69.3% / 451.0 | 22.9% | 50+10 DDIM steps; noisier 64×64 |
| **v19** | ESRGAN386-64 (`flags=91`, PixelShuffle 2×) | 5,659.7 KB | ~6,760 KB | 84.5% / 229.8 | 23.4% | Eliminated 2×2 grid (`0.998`); `lap=0.0132` |
| **v20** | Native 64×64 RF ADM-U-Net (`v3`, 9.34M NF4) | 5,656.7 KB | ~6,649 KB | 85.0% / 145.5* | 21.6% / 20.3% | `89.6%` ViT P(Persian); 25-step Heun ODE |
| **v21** | Native 128×128 `LateESRGAN128` (`flags_v3=1`) | 5,689.1 KB | ~6,681 KB | 82.9% / 198.1* | 22.6% / 20.9% | `90.1%` ViT P(Persian); 1:1 128×128 VGA 13h |
| **v22** | 128×128 Real+RealVisXL + 5-Coat Control | 5,690.3 KB | ~6,682 KB | 88.8% / **141.3*** | 13.9% / 16.4% | Lowest Aligned FID64; 5 selectable coats |
| **v23** | **8-Step Distilled RF (`128×128`, Default)** | 5,688.1 KB | ~6,680 KB | **90.2%** / 143.4* | 13.1% / 13.9% | 10.6× fewer NFEs (`0.42s` C / `3.27s` WASM) |
| **v24** | 11-Block `16×16×4` Latent RF DiT + `f=4` VAE | 5,732.4 KB | ~6,250 KB | 68.7% / 434.1* | 17.1% / 17.0% | Paradigm 2 (DiT): `+3.2` FID vs FP32; data-limited |
| **v25** | Karras Autoguidance + Streamed `64ch×8` Refiner | 6,119.1 KB | ~6,818 KB | 88.8% / 150.4* | 13.0% / 15.7% | Cleanest RF `128²` (`2x2=1.126`); disk-streamed |
| **v26** | Single-Pass `128×128` R3GAN / StyleGAN (`v5`) | 5,998.9 KB | ~6,800 KB | **93.4%** / 273.6* | **0.05% / 0.07%** | Paradigm 3: `0.17s` C, `lap=0.0154`, **mode collapsed** |
| **v27** | MaskGIT `16×16` Transformer + `f=8` VQGAN (`v6`) | 5,418.9 KB | ~6,440 KB | 92.3% / 194.8* | 6.0% / 5.1% | Paradigm 4: `512/512` codes, `2x2=0.979`, `1.35s` C |

*\*v20–v27 report N=64 Aligned Sim / Aligned FID (`c_int8_aligned_sim64` / `c_int8_aligned_fid64`).*

### Why `v26` Gets 93.4% Sim Yet 273.6 FID

Cosine Similarity (`Sim %`) only measures how close generated samples lie to the real Persian mean vector, so outputting the same sharp face on every seed scores high (`93.4%`). Pairwise Diversity (`0.05%` on `v26` vs `20.1%` for real 128×128 Persians) and FID's covariance term (`Tr(Σ_g + Σ_r - 2(Σ_g Σ_r)^½)`) both detect that `v26` collapsed onto a single mode. `v23` (`13.9%` diversity, `143.4` Aligned FID64) remains the default model.

## Building & Running

### MS-DOS / DOSBox-Staging (Prebuilt)
Copy three files into a DOS directory (`cputype=386`, `memsize=8`):
- `PERSIAN.EXE` (DJGPP 32-bit DPMI binary, `-march=i386 -mno-80387`)
- `CWSDPMI.EXE` (21 KB DPMI host)
- `PERSIAN.BIN` (active weights, default `v23`)

```sh
PERSIAN.EXE 20 CAT.BMP PERSIAN.BIN
```

### Compiling from Source

```sh
# MS-DOS (DJGPP + CWSDPMI)
gcc -O2 -march=i386 -mno-80387 -Wall persian386.c -o PERSIAN.EXE

# Native host (macOS / Linux)
cc -O2 -Wall persian386.c -o persian386
./persian386 20 CAT.BMP PERSIAN.BIN
```

### Evaluation

```sh
uv run eval_metrics.py --write
```
