"""
PERSIAN386 v14 — Real-ESRGAN Blind-Degradation 64x64 Pure-Integer Super-Res Refiner
Hypothesis: v12/v13's 64x64 C-INT8 gap comes from domain mismatch between clean
bicubic-downsampled 32x32 training inputs and slightly softer/grainier 32x32 INT8 U-Net
outputs. v14 keeps v12's winning SRNet64 + L1 + ResNet18(layer1+layer2) perceptual loss
(no over-clamped BN) and trains with realistic blind degradation:
  - Random 3x3 Gaussian blur (simulates DDIM smoothing)
  - Random area/bilinear/bicubic downsample
  - Stronger INT8/diffusion noise (sigma 0.01..0.06) + 6-bit quantization jitter + Q8.8
  - Mild unsharp-mask target sharpening so SRNet64 hallucinates crisp whiskers & eye catchlights
100% drop-in compatible with flags=7 PERSIAN.BIN!
"""
import math
import os
import copy
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from train import TinyUNet386, ddim_sample, DDIM_STEPS
from train_sr64 import SRNet64, SRConvBNReLU6, ResNetPerceptualLoss, ensure_64px_datasets, save_grid_64


def gaussian_blur_3x3(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = torch.tensor([math.exp(-0.5 * (i * i) / (sigma * sigma)) for i in (-1, 0, 1)], device=x.device, dtype=x.dtype)
    k = k / k.sum()
    k2d = (k[:, None] * k[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k2d, groups=3)


def make_blind_degraded_32(y64: torch.Tensor) -> torch.Tensor:
    """Realistic Real-ESRGAN-style blind degradation matching 386 INT8 U-Net 32x32 outputs."""
    x = y64
    # 55% chance of mild Gaussian blur before downsample (simulates DDIM smoothing)
    if torch.rand(1).item() < 0.55:
        sigma_b = 0.35 + torch.rand(1).item() * 0.55
        x = gaussian_blur_3x3(x, sigma_b)

    mode_r = torch.rand(1).item()
    if mode_r < 0.45:
        x32 = F.interpolate(x, size=(32, 32), mode="area")
    elif mode_r < 0.80:
        x32 = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False, antialias=True)
    else:
        x32 = F.interpolate(x, size=(32, 32), mode="bicubic", align_corners=False, antialias=True)

    # Diffusion + INT8 residual noise (sigma 0.01..0.06)
    sigma_n = 0.01 + torch.rand((y64.shape[0], 1, 1, 1), device=y64.device) * 0.05
    x32 = (x32 + torch.randn_like(x32) * sigma_n).clamp(-1.0, 1.0)

    # 40% chance of mild 6-bit quantization jitter (simulates accumulated INT8 rounding)
    if torch.rand(1).item() < 0.40:
        x32 = torch.round(x32 * 48.0) / 48.0

    # Exact Q8.8 rounding matching persian386.c
    x32 = torch.round(x32 * 256.0) / 256.0
    return x32


def unsharp_target(y64: torch.Tensor, amount: float = 0.20) -> torch.Tensor:
    blur = gaussian_blur_3x3(y64, 0.8)
    return (y64 + amount * (y64 - blur)).clamp(-1.0, 1.0)


def main():
    ensure_64px_datasets()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training v14 SRNet64 (Blind Degradation + Unsharp Perceptual Target) on: {device}", flush=True)

    afhq64 = np.load("data/afhq_cats_64.npy")
    p64 = np.load("data/persian_faces_64.npy")
    # 5,653 AFHQ64 + 12x 200 Oxford Persian64 = 8,053 crisp 64x64 cat faces
    all64 = np.concatenate([afhq64] + [p64] * 12, axis=0)
    y_all = (torch.from_numpy(all64).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    print(f"v14 SR64 dataset: {y_all.shape}", flush=True)

    sr = SRNet64(c=32).to(device)
    ema_sr = copy.deepcopy(sr).to(device)
    perc_loss = ResNetPerceptualLoss(device)
    n_params = sum(p.numel() for p in sr.parameters())
    print(f"SRNet64 parameters: {n_params:,}", flush=True)

    epochs = 120
    batch_size = 64
    base_lr = 1.5e-3
    min_lr = 1.5e-5
    optimizer = torch.optim.AdamW(sr.parameters(), lr=base_lr, weight_decay=2e-4)
    n_data = y_all.shape[0]
    global_step = 0

    for epoch in range(1, epochs + 1):
        # Gentle Q8.8 activation QAT in final 35 epochs
        qat_on = epoch > (epochs - 35)
        for m in sr.modules():
            if isinstance(m, SRConvBNReLU6):
                m.qat_q88 = qat_on

        progress = (epoch - 1) / max(1, epochs - 1)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        sr.train()
        perm = torch.randperm(n_data, device=device)
        tot_l1, tot_p, steps = 0.0, 0.0, 0
        for i in range(0, n_data, batch_size):
            idx = perm[i : i + batch_size]
            y64 = y_all[idx]
            flip = torch.rand((y64.shape[0], 1, 1, 1), device=device) < 0.5
            y64 = torch.where(flip, torch.flip(y64, dims=[3]), y64)
            x32 = make_blind_degraded_32(y64)
            y64_sharp = unsharp_target(y64, amount=0.20)

            pred64 = sr(x32)
            l1 = F.l1_loss(pred64, y64_sharp)
            pl = perc_loss(pred64, y64_sharp)
            loss = l1 + 0.25 * pl

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sr.parameters(), 1.0)
            optimizer.step()

            global_step += 1
            ema_decay = min(0.996, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, p in zip(ema_sr.parameters(), sr.parameters()):
                    pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                for be, b in zip(ema_sr.buffers(), sr.buffers()):
                    be.copy_(b)

            tot_l1 += l1.item()
            tot_p += pl.item()
            steps += 1

        if epoch % 20 == 0 or epoch == 1 or epoch == epochs:
            print(f"[v14-SR64] Epoch {epoch:3d}/{epochs} | l1={tot_l1/steps:.4f} | perc={tot_p/steps:.4f} | qat={qat_on} | lr={lr:.5f}", flush=True)

    # Recalibrate BN stats on ema_sr with realistic blind-degraded inputs
    ema_sr.train()
    for m in ema_sr.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    with torch.no_grad():
        for _ in range(150):
            idx = torch.randint(0, n_data, (64,), device=device)
            _ = ema_sr(make_blind_degraded_32(y_all[idx]))
    ema_sr.eval()

    torch.save({"model": ema_sr.state_dict(), "channels": 32}, "out/sr64_v14.pt")
    print("Saved out/sr64_v14.pt", flush=True)

    # Generate 64x64 preview using v10 (best 32x32 model) + v14 blind-degradation SRNet64
    ckpt = torch.load("out/persian_unet386_v10.pt", map_location="cpu", weights_only=False)
    unet = TinyUNet386(
        time_dim=64,
        channels=tuple(ckpt["channels"]),
        residual=bool(ckpt["residual"]),
        use_bot_attn=bool(ckpt.get("use_bot_attn", True)),
        attn_dim=int(ckpt.get("attn_dim", 64)),
    ).to(device)
    unet.load_state_dict(ckpt["model"])
    unet.eval()
    imgs32 = ddim_sample(unet, 16, ckpt["alphas_cumprod"], device, steps=DDIM_STEPS, cfg_scale=2.5, target_class=1)
    x32_t = (torch.from_numpy(imgs32).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    with torch.no_grad():
        x64_t = ema_sr(x32_t)
    imgs64 = ((x64_t.clamp(-1, 1) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
    save_grid_64(imgs64, "out/v14_pytorch.png", cols=4, scale=2)
    print("Saved 64x64 super-resolved 4x4 grid to out/v14_pytorch.png", flush=True)


if __name__ == "__main__":
    main()
