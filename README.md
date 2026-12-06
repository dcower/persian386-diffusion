# PERSIAN386 — 386 / MS-DOS Persian Cat Diffusion Model

A complete, end-to-end **image diffusion model** that generates 32×32 RGB images of **Persian cats**, engineered to run on an **Intel 80386 CPU** (no 387 FPU required) under **MS-DOS with 8MB RAM**.

Live showcase: **https://dcower.github.io/persian386-diffusion/**

## Hardware Target & Resource Budget

| Resource | Target Limit | PERSIAN386 Usage |
|---|---|---|
| CPU | Intel 80386 (32-bit, no FPU) | Pure integer C99 (`int8` / `int16` / `int32` / `int64`) |
| OS | MS-DOS + DPMI (CWSDPMI / DOS4GW) | VGA Mode 13h (`320×200×256`) + 24-bit `CAT.BMP` |
| RAM | 8 MB | **~450 KB total** (125 KB weights + 230 KB buffers) |
| Storage | 360 KB / 1.44 MB floppy | `PERSIAN.BIN` = **124.9 KB** (118,368 INT8 weights) |

## Architecture

- **Resolution**: 32×32 RGB (zoomed 6× to 192×192 centered on VGA Mode 13h with a 6×6×6 RGB DAC palette).
- **Network**: 3-level Tiny U-Net (`16 → 32 → 64` channels, 11 `Conv3x3` layers, `ReLU6` activations, 20-step deterministic DDIM sampler).
- **Zero-FPU Fixed-Point Tricks**:
  - **BatchNorm folding**: All `BatchNorm2d` layers are algebraically folded into `Conv3x3` weights/biases at export time.
  - **Precomputed time embeddings**: Sinusoidal + MLP time biases are precomputed for all 20 DDIM steps into Q8.8 `int16` tables.
  - **Per-output-channel INT8 quantization**: `int8` weights with per-channel Q16.16 rescale factors and Q8.8 `int16` activations.
  - **Pure-integer Gaussian PRNG**: `xorshift32` + Irwin-Hall ($n=12$) on `[-128, 127]` yields exact mean $0$, $\sigma = 256$ ($1.0$ in Q8.8) with zero floats.

## Hillclimbing Progress

| Iter | Architecture | `PERSIAN.BIN` | RAM | Loss | 386 INT8 Sim / FID | Notes |
|---|---|---|---|---|---|---|
| **v1** | 3-Level Tiny U-Net (`16→32→64`, 8×8) | 124.9 KB | ~450 KB | 0.0722 | — | Baseline; proved zero-FPU INT8 pipeline |
| **v2** | 4-Level U-Net (`24→48→96→128`, 4×4) | 816.6 KB | ~1,201 KB | 0.0557 | — | 15 Conv3x3 layers, 30-step DDIM; unaligned poses blur faces |
| **v3** | 4-Level U-Net + Aligned Faces + Min-SNR-5 | 816.6 KB | ~1,201 KB | 0.0239 | 56.9% / 555.5 | Aligned cat face crops + Min-SNR-5; crisp eyes, noses, ears |
| **v4** | Two-Stage Cat-Face Pretrain → Persian | 816.6 KB | ~1,201 KB | 0.0231 | 63.2% / 503.9 | 450ep 1,181 cat faces → 800ep Persian fine-tune; sharper faces |
| **v5** | Clamped Min-SNR + Unweighted MSE + BN Recal | 816.6 KB | ~1,201 KB | — | 72.3% / 427.4 | Fixed low-t denoising; silky fur, crisp eyes/noses/ears |
| **v6** | Residual U-Net (`32→64→128→192`) + AFHQ + CFG | 1,590.4 KB | ~2,104 KB | — | 80.7% / 257.9 | 5.6K AFHQ cats + 2-class integer CFG (`w=1.5`); studio-sharp faces |
| **v7** | Mined AFHQ Persians + QAT + CFG (`w=2.5`) | 1,590.4 KB | ~2,104 KB | — | **83.2%** / 261.1 | Top-250 mined AFHQ Persians + STE Q8.8 QAT; 16/16 crisp faces |
| **v8** | Wide `48→96→160→256` Residual U-Net + CFG | 2,743.8 KB | ~3,494 KB | — | 82.3% / 270.4 | PyTorch `86.8% / 218.5`; 16/16 photorealistic Persian faces |
| **v9** | Full STE INT8 Weight+Act QAT + CFG (`w=2.0`) | 2,743.8 KB | ~3,494 KB | 0.0507 | 82.6% / 279.1 | Lowest MSE `0.0507`; full weight+activation QAT |
| **v10** | Wide Residual U-Net + **4×4 Int Self-Attention** | 2,811.3 KB | ~3,570 KB | — | **83.9% / 259.5** | PyTorch `87.5% / 222.5`; 16/16 symmetrical Persian faces |
| **v11** | From-Scratch Co-Adapted 4×4 Attn + QAT | 2,811.3 KB | ~3,570 KB | — | 81.6% / 267.2 | PyTorch `86.0% / 224.2`; cleaner quantization scales |
| **v12** | **64×64 Pure-Integer 2× Super-Res (`flags=7`)** | 2,841.1 KB | ~3,615 KB | — | 74.5% / 394.0 | 64×64 native benchmark (`pt 81.9% / 291.0`); 3× zoom VGA 13h |
| **v13** | 64×64 Full-QAT Super-Res (`flags=7`) | 2,841.1 KB | ~3,615 KB | — | 73.2% / 410.3 | 64×64 native benchmark (`pt 80.7% / 307.2`); silky-smooth 64×64 |
| **v14** | 64×64 Blind-Degradation SR (`flags=7`) | 2,841.1 KB | ~3,615 KB | — | 73.2% / 426.6 | 64×64 native benchmark (`pt 80.2% / 322.5`); v12 remains 64×64 best |
| **v15** | **8MB Max-Memory (`64→128→224→352` + 64ch SR)** | 5,399.5 KB | ~6,702 KB | — | 77.6% / 332.7 | 64×64 native (`pt 82.2% / 264.9`); adaptive 256-color VGA 13h |
| **v16** | **8MB + Q4.11 Activations (`flags=15`, 50 steps)** | 5,445.9 KB | ~6,748 KB | — | 77.5% / 328.5 | `pt 82.3% / 266.3` |
| **v17** | **8MB + 8×8 & 4×4 Attn + QAT (`flags=31`)** | 5,505.2 KB | ~6,839 KB | — | 80.4% / 287.9 | `pt 81.5% / 279.3`; PRNG+attn fixed |
| **v18** | Cascaded 64×64 Cond Diffusion (`flags=59`) | 5,459.9 KB | ~6,794 KB | 0.0304 | 69.3% / 451.0 | 50+10 DDIM steps |
| **v19** | **ESRGAN386-64 (`flags=91`, PixelShuffle 2×)** | 5,659.7 KB | ~6,760 KB | — | 84.5% / 229.8 | Best 64×64 legacy Sim/FID (`pt 85.7% / 218.0`); 2.5× sharper |
| **v20** | **Native 64×64 RF ADM-U-Net (`v3`, 9.34M `NF4-blk36`)** | 5,656.7 KB | ~6,649 KB | — | **86.6% / 145.5** *(64-samp)* | **89.6% ViT P(Persian)** (beats FP32 `86.1%`); 25-step Heun |
| **v21** | **Native 128×128 `LateESRGAN128` (`flags_v3=1`)** | 5,689.1 KB | ~6,681 KB | — | 82.9% / 198.1 *(128² 64-samp)* | **90.1% ViT P(Persian)**; 1:1 128×128 VGA 13h |
| **v22** | **128×128 Real+RealVisXL Studio + 5-Coat Control (`num_classes=8`)** | 5,690.3 KB | ~6,682 KB | — | 88.8% / **141.3** *(128² 64-samp)* | `197.2` 16-samp Aligned FID; 5 coat classes |
| **v23** | **8-Step Adversarial RF Distillation (`128×128`, 15× faster WASM)** | 5,688.1 KB | ~6,680 KB | — | **90.2%** / 143.4 *(128² 64-samp)* | **First >90% Sim** (`3.27s` WASM, `0.42s` native C, 5 coats) |
| **v24** | 11-Block `16×16×4` Latent RF DiT + `f=4` GAN-VAE (`version=4`) | 5,732.4 KB | ~6,250 KB | 0.1383 | 68.7% / 434.1 *(128² 64-samp)* | Latent DiT paradigm comparison (`+3.2` FID vs FP32); `v23` remains champion |
| **v25** | **Karras Autoguidance + Disk-Streamed `64ch×8` Refiner (`flags_v3=6`)** | 6,119.1 KB | ~6,818 KB | 0.1445 | 88.8% / 150.4 *(128² 64-samp)* | Cleanest `128×128` fur (`2x2=1.126`); 2.2× faster (`5.42s` native C); `v23` remains default |
| **v26** | **Single-Pass `128×128` Pure-Integer R3GAN / StyleGAN (`version=5`)** | 5,998.9 KB | ~6,800 KB | 1.51 | **93.4%** / 273.6 *(128² 64-samp)* | **Highest Sim (`93.4%`) & sharpest (`lap=0.0154`)** in 1 pass (`0.17s` C / `0.95s` WASM); `v23` remains default |
| **v27** | **MaskGIT `16×16` Transformer + `f=8` VQGAN `128×128` (`version=6`)** | 5,418.9 KB | ~6,440 KB | 5.3202 | 92.3% / 194.8 *(128² 64-samp)* | **4th paradigm**: `512/512` VQ codes, 8-step unmask, `2x2=0.979`, `1.35s` C; `v23` remains default |

## Results

### 386 Pure-Integer INT8 C Engine (`persian386.c` + `PERSIAN.BIN`)
![386 INT8 C Engine Samples](out/c_int8_samples.png)

### PyTorch Float32 Reference (Epoch 800, EMA)
![PyTorch Float32 Samples](out/samples_ep0800.png)

## Building & Running

### Run on MS-DOS / DOSBox (Prebuilt)
Copy these 3 runtime files to your MS-DOS / DOSBox directory (8 MB RAM, 386+):
- `PERSIAN.EXE` (32-bit DPMI binary)
- `CWSDPMI.EXE` (DPMI host)
- `PERSIAN.BIN` (active INT8 weights)

Then run:
```sh
PERSIAN.EXE 20 CAT.BMP PERSIAN.BIN
```

### MS-DOS (DJGPP + CWSDPMI)
```sh
gcc -O2 -march=i386 -Wall persian386.c -o PERSIAN.EXE
PERSIAN.EXE 42 CAT.BMP PERSIAN.BIN
```

### MS-DOS (OpenWatcom / DOS4GW)
```sh
wcl386 -3r -ox persian386.c -fe=PERSIAN.EXE
```

### Native Host (macOS / Linux)
```sh
cc -O2 -Wall persian386.c -o persian386
./persian386 42 CAT.BMP PERSIAN.BIN
```

## Training Pipeline

```sh
uv run --with datasets --with pillow --with numpy python3 prepare_data.py
uv run --with torch --with numpy --with pillow python3 train.py
uv run --with torch --with numpy --with pillow python3 export_int8.py
```
