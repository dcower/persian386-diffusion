"""
PERSIAN386 v21 — Native 128x128 Late-PixelShuffle ESRGAN (`flags_v3 = 1`).

What changed vs v20 (`train_v20.py`):
  - v20 generates sharp native 64x64 Persian cats via Space-to-Depth Rectified Flow (`32x32x12`).
  - v21 appends `LateESRGAN128` (`3->32 -> 3x 32->32 res>>2 -> 32->12` PixelShuffle 2x + Bilinear 2x skip,
    only ~32 KB INT8, ZERO extra 386 RAM!) onto v20 -> `models/persian_v21.bin` (`flags_v3=1`) for true
    1:1 **128x128** native VGA Mode 13h rendering!
  - Trained on `data_v2/persian_aligned_128.npy` + `data_v2/cats_aligned_128.npy` with:
      1. Paired warmup: L1 + VGG19-LPIPS + FFT high-freq loss on mildly degraded 64->128 pairs.
      2. Adversarial + Unpaired v20 Domain Adaptation: 128x128 Spectral-Norm PatchGAN (RaGAN) +
         real v20 64x64 samples upscaled to 128x128 with downscale cycle L1 + D fooling + Q4.11/INT8 QAT!

Usage:
  Full MPS run: uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v21_esrgan128.py
  CPU dry run : uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v21_esrgan128.py --smoke
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from persian import (
    ADMUNetV3,
    LateESRGAN128,
    PatchDiscriminator,
    VGG19PerceptualLoss,
    augment_canonical,
    export_v3_bin,
    fft_hf_loss,
    load_v20_checkpoint,
    ragan_d_loss,
    ragan_g_loss,
    sample_rf_v3,
    save_grid,
    verify_v3_bin,
)


def make_degraded_64(hr128: torch.Tensor) -> torch.Tensor:
    """Create realistic 64x64 LR inputs matching v20 Space-to-Depth sharpness & minor INT8 noise."""
    lr64 = F.interpolate(hr128, size=(64, 64), mode="area")
    noise = torch.randn_like(lr64) * (0.015 * torch.rand((lr64.shape[0], 1, 1, 1), device=lr64.device))
    return (lr64 + noise).clamp(-1.0, 1.0)


def load_data_128(smoke: bool, device: torch.device) -> torch.Tensor:
    if smoke:
        return torch.randn((8, 3, 128, 128), device=device).clamp(-1.0, 1.0)
    p128 = np.load("data_v2/persian_aligned_128.npy")
    c128 = np.load("data_v2/cats_aligned_128.npy")
    rng = np.random.default_rng(2021)
    c_sub = c128[rng.choice(len(c128), size=min(3600, len(c128)), replace=False)]
    p_up = np.concatenate([p128] * 4, axis=0)
    arr = np.concatenate([c_sub, p_up], axis=0)
    return torch.from_numpy(arr).float().permute(0, 3, 1, 2) / 127.5 - 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v20-ckpt", default="out/persian_v20.pt")
    ap.add_argument("--out-bin", default="models/persian_v21.bin")
    ap.add_argument("--out-pt", default="out/esr128_v21.pt")
    ap.add_argument("--warmup-epochs", type=int, default=20)
    ap.add_argument("--gan-epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="1-batch CPU dry run")
    args = ap.parse_args()

    device = torch.device("cpu" if args.smoke else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[v21] LateESRGAN128 on {device} (smoke={args.smoke})", flush=True)

    # 1. Load base v20 U-Net (or tiny mock U-Net in --smoke mode)
    if args.smoke:
        base_unet = ADMUNetV3(channels=(16, 32, 48, 64), num_res=1, gn_groups=8, attn_mask=0b1000).to(device)
        v20_bank_64 = torch.randn((8, 3, 64, 64), device=device).clamp(-1.0, 1.0)
    else:
        base_unet = load_v20_checkpoint(args.v20_ckpt, device)
        print("[v21] Sampling 128 unpaired v20 64x64 cats for domain adaptation...", flush=True)
        chunks = [
            sample_rf_v3(base_unet, 16, device, steps=25, cfg_scale=2.5, solver="heun", seed=100 + k, return_tensor=True).cpu()
            for k in range(8)
        ]
        v20_bank_64 = torch.cat(chunks, dim=0)

    x128_all = load_data_128(args.smoke, device)
    esr = LateESRGAN128(c=32, n_res=3, quant_fmt=0).to(device)
    ema_esr = copy.deepcopy(esr).to(device)
    disc = PatchDiscriminator(in_ch=3, base_ch=64, n_down=4).to(device)
    vgg = VGG19PerceptualLoss(pretrained=not args.smoke).to(device)

    opt_g = torch.optim.AdamW(esr.parameters(), lr=3e-4, betas=(0.9, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1.5e-4, betas=(0.5, 0.99))

    warmup_eps = 1 if args.smoke else args.warmup_epochs
    gan_eps = 1 if args.smoke else args.gan_epochs
    bs = 4 if args.smoke else args.batch_size
    n_data = x128_all.shape[0]

    # 2. Phase 1: Paired L1 + VGG19-LPIPS + FFT warmup
    for ep in range(1, warmup_eps + 1):
        esr.train()
        perm = torch.randperm(n_data)
        tot = 0.0
        for step, i in enumerate(range(0, n_data, bs)):
            hr = augment_canonical(x128_all[perm[i : i + bs]].to(device))
            lr = make_degraded_64(hr)
            sr = esr(lr)
            loss = F.l1_loss(sr, hr) + 0.15 * vgg(sr, hr) + 0.05 * fft_hf_loss(sr, hr, hf_boost=2.0)
            opt_g.zero_grad(); loss.backward(); opt_g.step()
            tot += loss.item()
            if args.smoke:
                break
        print(f"[v21-Warmup] Ep {ep:2d}/{warmup_eps} | loss={tot / max(1, step + 1):.4f}", flush=True)
    ema_esr.load_state_dict(esr.state_dict())

    # 3. Phase 2: RaGAN + VGG19 + FFT + Unpaired v20 Domain Adaptation + QAT
    esr.set_qat(True)
    for ep in range(1, gan_eps + 1):
        esr.train(); disc.train()
        perm = torch.randperm(n_data)
        tot_g, tot_d = 0.0, 0.0
        for step, i in enumerate(range(0, n_data, bs)):
            hr = augment_canonical(x128_all[perm[i : i + bs]].to(device))
            lr = make_degraded_64(hr)
            unp_idx = torch.randint(0, v20_bank_64.shape[0], (hr.shape[0],))
            lr_v20 = v20_bank_64[unp_idx].to(device)

            # Discriminator step (real 128x128 vs paired SR + unpaired v20 SR; updated every 2 steps for balanced RaGAN)
            if step % 2 == 0:
                with torch.no_grad():
                    sr_pair_d = esr(lr)
                    sr_unp_d = esr(lr_v20)
                d_loss = 0.5 * ragan_d_loss(disc(hr), disc(sr_pair_d)) + 0.5 * ragan_d_loss(disc(hr), disc(sr_unp_d))
                opt_d.zero_grad(); d_loss.backward(); opt_d.step()
                tot_d += d_loss.item()

            # Generator step
            sr_pair = esr(lr)
            sr_unp = esr(lr_v20)
            cycle_l1 = F.l1_loss(F.interpolate(sr_unp, size=(64, 64), mode="area"), lr_v20)
            with torch.no_grad():
                r_logits = disc(hr)
            g_adv = 0.5 * ragan_g_loss(r_logits, disc(sr_pair)) + 0.5 * ragan_g_loss(r_logits, disc(sr_unp))
            g_loss = (
                0.6 * F.l1_loss(sr_pair, hr)
                + 0.25 * vgg(sr_pair, hr)
                + 0.08 * fft_hf_loss(sr_pair, hr, hf_boost=2.0)
                + 0.4 * cycle_l1
                + 0.015 * g_adv
            )
            opt_g.zero_grad(); g_loss.backward()
            torch.nn.utils.clip_grad_norm_(esr.parameters(), 1.0)
            opt_g.step()

            with torch.no_grad():
                for pe, p in zip(ema_esr.parameters(), esr.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
            tot_g += g_loss.item()
            if args.smoke:
                break
        if ep % 3 == 0 or ep == 1 or ep == gan_eps:
            print(f"[v21-GAN+QAT] Ep {ep:2d}/{gan_eps} | g={tot_g / max(1, step + 1):.4f} d={tot_d / max(1, (step + 2) // 2):.4f}", flush=True)

    # 4. Export PERSIAN.BIN v3 with flags_v3=1 and verify byte alignment
    out_bin = os.path.join(tempfile.gettempdir(), "smoke_v21.bin") if args.smoke else args.out_bin
    size_kb = export_v3_bin(base_unet, out_bin, rf_steps=4 if args.smoke else 25, esr128=ema_esr)
    info = verify_v3_bin(out_bin)
    print(f"[v21] Verified binary: {info} ({size_kb} KB)", flush=True)

    if not args.smoke:
        os.makedirs("out", exist_ok=True)
        torch.save({"esr128": ema_esr.state_dict()}, args.out_pt)
        imgs128 = sample_rf_v3(base_unet, 16, device, steps=25, cfg_scale=2.5, solver="heun", seed=42, esr128=ema_esr)
        save_grid(imgs128, "out/v21_pytorch_128.png", cols=4, scale=1)
        print("[v21] Saved out/v21_pytorch_128.png & models/persian_v21.bin!", flush=True)
    else:
        imgs = sample_rf_v3(base_unet, 2, device, steps=2, cfg_scale=2.0, solver="euler", seed=42, esr128=ema_esr)
        assert imgs.shape == (2, 128, 128, 3), f"Unexpected shape {imgs.shape}"
        os.remove(out_bin)
        print("[v21] SMOKE TEST PASSED!", flush=True)


if __name__ == "__main__":
    main()
