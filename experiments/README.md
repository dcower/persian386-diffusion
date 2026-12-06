# PERSIAN386 Experimental Roadmap (`v20` → `v27`)

All `v21..v27` experiments share the modular [`persian/`](../persian/) library so each script stays ~180–210 lines, self-contained, and easy to compare against the previous milestone — while remaining **100% bit-exact** with [`persian_v3.h`](../persian_v3.h), [`persian_v4.h`](../persian_v4.h), [`persian_v5.h`](../persian_v5.h), and [`persian_v6.h`](../persian_v6.h).

Pits **4 distinct generative paradigms** head-to-head inside 8 MB RAM on a 1991 Intel 80386:
- **Pixel Rectified Flow U-Net** (`v20–v23`, `v25`)
- **Latent Diffusion Transformer (DiT)** (`v24`)
- **Single-Pass Style-Modulated R3GAN / StyleGAN2** (`v26`)
- **Discrete Visual Token MaskGIT + `f=8` VQGAN** (`v27`)

---

## Version Comparison (`v20` vs `v21` vs `v22` vs `v23` vs `v24` vs `v25` vs `v26` vs `v27`)

| Version | Script | Binary Format | Output Res | Architecture & Key Idea | Steps / Solver | Weight Size | Peak 386 RAM | What Changed vs Previous |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **v20** | [`train_v20.py`](../train_v20.py) | `v3` (`flags_v3=0`) | `64×64` | Native 64×64 Space-to-Depth (`32×32×12`) Rectified Flow ADM-U-Net (`64,128,192,320`, 4H MHSA @ 8×8+4×4, NF4-blk36 + INT8/INT16) on aligned `data_v2/` | 25 Heun + CFG `[0.15, 0.85]` | 5,657 KB (9.3M params) | ~6.6 MB | Eliminates 32×32 SR blur bottleneck; DDIM → Rectified Flow + NF4-blk36 4-bit compression |
| **v21** | [`v21_esrgan128.py`](./v21_esrgan128.py) | `v3` (`flags_v3=1`) | **`128×128`** | Appends `LateESRGAN128` (`3→32`, 3× `32→32 res>>2`, `32→12` PixelShuffle 2× + Bilinear 2× skip) trained with RaGAN + VGG19-LPIPS + FFT + Unpaired v20 domain adaptation + QAT | 25 Heun + 1-pass SR | 5,689 KB (+32.4 KB) | ~6.6 MB (+0 KB) | True 1:1 **128×128** native VGA Mode 13h rendering at zero extra RAM |
| **v22** | [`v22_synth_teacher.py`](./v22_synth_teacher.py) | `v3` (`num_classes=8`) | `64×64` / `128×128` | `RealVisXL_V4.0_Lightning` 2,600+ aligned studio Persians (CatFLW + ViT `P>=0.85` + pHash dedup) across 5 coats × 5 eyes × 4 lighting -> multi-class coat conditioning (`white/ginger/silver/black/calico`) | 25 Heun + Coat Class ID | 5,690 KB (+1.3 KB) | ~6.6 MB | 3× larger aligned Persian corpus + selectable coat-color conditioning (`class_emb[8×128]`) |
| **v23** | [`v23_step_distill.py`](./v23_step_distill.py) | `v3` (`flags_v3=0/1`) | `64×64` / `128×128` | **8-Step CFG-Baked Adversarial Rectified Flow Distillation**: 2-microstep CFG teacher chord straightening + frozen-ResNet18 `ProjectedDiscriminator` (ADD-style) + NF4/INT8 QAT | **8 Euler** (`cfg=1.0`) | 5,689 KB | ~6.6 MB | ~10× fewer NFEs (~6× faster on 386/WASM) and dramatically lower cumulative INT8 drift |
| **v24** | [`v24_latent_dit.py`](./v24_latent_dit.py) | **`v4`** (`version=4`) | `64×64` (`128×128` opt) | **`f=4` Bounded GAN-VAE** (`64×64×3 ↔ 16×16×4`, `4*tanh(z/4)`, 372 KB pure-int decoder) + **11-Block Latent RF DiT** (`N=64`, `d=192`, 3H×64, RMSNorm + GELU + AdaLN-Single, pure INT8!) | 25 Heun + VAE Decode | 5,700 KB (5,732 KB w/ 128²) | ~6.2 MB | Replaces spatial U-Net with global self-attention in **every** layer + zero 4-bit quantization loss |
| **v25** | [`v25_autoguidance_stream.py`](./v25_autoguidance_stream.py) | `v3` (`flags_v3=6`) | **`128×128`** | **Karras Autoguidance** (`flags_v3 \|= 2`: 156 KB weak bad-model replaces CFG uncond) + **Phase-Level Disk Streaming** (`flags_v3 \|= 4`: 64ch×8-res 301 KB Stage-2 refiner loaded after freeing Stage-1!) | 25 Heun + AutoG + Stream SR | 6,117 KB on disk (5,816 KB S1) | **~6.8 MB** (streamed) | Removes CFG oversaturation/diversity drop + unlocks 9× larger 128×128 refiner inside 8 MB RAM |
| **v26** | [`v26_r3gan128.py`](./v26_r3gan128.py) | **`v5`** (`version=5`) | **`128×128`** | **Single-Pass R3GAN / StyleGAN2-ADA**: `z(128)→w(256)` + `4→128` Channel-RMSNorm StyleResBlocks (`288..32`, `NF4-blk36`+`INT8`+`INT16` `to_rgb`, RpGAN + R1/R2 + ADA, overlap strip-tiled 64²/128²) | **1 single pass** (`<50ms` WASM!) | ~5,520 KB (8.9M params) | **~6.6 MB** (strip-tiled) | **Non-diffusion paradigm #1**: 1–3s on real 386DX, `<50ms` in WASM, enables live latent `w` morphing! |
| **v27** | [`v27_var_tokens.py`](./v27_var_tokens.py) | **`v6`** (`version=6`) | `64×64` (**`128×128`** opt) | **Discrete Visual Token MaskGIT + `f=8` VQGAN**: `K=512` EMA codebook (`8×8` tokens, ~455 KB pure-int decoder + optional `esr128`) + 10-block INT8 MaskGIT Transformer (`N=64, d=192`, `EXP_LUT` top-k sampling) | **8 parallel unmask** passes | ~5,280 KB (~5,312 KB w/ 128²) | **~6.4 MB** | **Non-diffusion paradigm #2**: discrete visual tokens, ~10× faster than pixel diffusion, zero noise schedule! |

---

## Modular Library (`persian/`)

- [`persian/blocks_v3.py`](../persian/blocks_v3.py): `ADMResBlockV3`, `MHSAV3`, `ADMUNetV3`, `LateESRGAN128`, `Stage2StreamESR128`, STE quantization (`NF4-blk36`, `INT8`, `INT16`, `Q4.11`), and `sample_rf_v3` (Euler / AB2 / Heun + CFG / Autoguidance).
- [`persian/export_v3.py`](../persian/export_v3.py): Byte-exact `PERSIAN.BIN v3` serializer & pure-Python EOF verifier supporting `flags_v3` bit0 (`LateESRGAN128`), bit1 (nested Autoguidance bad-model), bit2 (Phase-Level Disk-Streamed Stage-2), and multi-class `num_classes` coat conditioning.
- [`persian/losses.py`](../persian/losses.py): Spectral-Norm `PatchDiscriminator` (64×64 / 128×128), frozen-ResNet18 `ProjectedDiscriminator`, `VGG19PerceptualLoss`, `fft_hf_loss`, RaGAN / Hinge helpers, and `rf_logit_normal_loss`.
- [`persian/latent_dit.py`](../persian/latent_dit.py): `f=4` Bounded `LatentGANVAE` (`64×64×3 ↔ 16×16×4`, ~372 KB pure-int decoder), 11-block `LatentDiTV4` (`RMSNorm1D`, `GELU`, `AdaLN-Single`), `sample_rf_v4`, and byte-exact `PERSIAN.BIN v4` (`version=4`) serializer & verifier.
- [`persian/stylegan386.py`](../persian/stylegan386.py): Single-pass `128×128` `StyleGAN386V5` (`ChannelRMSNorm2D`, `StyleResBlockV5`, `w_avg` truncation), `R3GANDiscriminator128`, `rpgan_d_loss`/`rpgan_g_loss`, `zero_centered_gp` (R1/R2), `ada_diff_augment`, and byte-exact `PERSIAN.BIN v5` (`version=5`) serializer & verifier.
- [`persian/var_tokens.py`](../persian/var_tokens.py): `f=8` `VQGANV6` (`VectorQuantizerEMA` with dead-code revival + pure-int `VQGANDecoderV6`), 10-block `MaskGITTransformerV6`, `maskgit_loss`, `sample_maskgit_v6`, and byte-exact `PERSIAN.BIN v6` (`version=6`) serializer & verifier.

---

## Quick Commands

### CPU Smoke Tests (Zero GPU Usage, ~2–5s each)
```bash
uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v21_esrgan128.py --smoke
uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v23_step_distill.py --smoke
uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v24_latent_dit.py --smoke
uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v25_autoguidance_stream.py --smoke
uv run --with torch --with numpy --with pillow python3 experiments/v26_r3gan128.py --smoke
uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v27_var_tokens.py --smoke
```

### Full MPS Training Runs (Run One at a Time)
```bash
uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v21_esrgan128.py              # -> models/persian_v21.bin (128x128)
uv run experiments/v22_synth_teacher.py                                                                             # -> data_v2/synth_persian_aligned_{64,128}.npy
uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v23_step_distill.py           # -> models/persian_v23.bin (8-step CFG-baked)
uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v24_latent_dit.py             # -> models/persian_v24.bin (version=4 Latent DiT)
uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v25_autoguidance_stream.py    # -> models/persian_v25.bin (Autoguidance + Streamed SR)
uv run --with torch --with numpy --with pillow python3 experiments/v26_r3gan128.py                                  # -> models/persian_v26.bin (version=5 Single-Pass R3GAN 128x128)
uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v27_var_tokens.py             # -> models/persian_v27.bin (version=6 MaskGIT + f=8 VQGAN)
```
