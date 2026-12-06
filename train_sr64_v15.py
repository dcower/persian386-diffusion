"""
PERSIAN386 v15 — 64-Channel Pure-Integer 2x Super-Resolution Refiner (32x32 -> 64x64)
4x higher capacity than v12's 32ch SRNet64 (114K params, ~115 KB INT8 weights),
using v12's winning clean L1 + ResNet18(layer1+layer2) perceptual loss + gentle Q8.8 QAT.
"""
import math
import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from train import TinyUNet386, ddim_sample
from train_sr64 import SRNet64, SRConvBNReLU6, ResNetPerceptualLoss, ensure_64px_datasets, make_degraded_32, save_grid_64


def main():
    ensure_64px_datasets()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training v15 64-Channel SRNet64 on: {device}", flush=True)

    afhq64 = np.load("data/afhq_cats_64.npy")
    p64 = np.load("data/persian_faces_64.npy")
    all64 = np.concatenate([afhq64] + [p64] * 12, axis=0)
    y_all = (torch.from_numpy(all64).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    print(f"v15 64ch SR dataset: {y_all.shape}", flush=True)

    sr = SRNet64(c=64).to(device)
    ema_sr = copy.deepcopy(sr).to(device)
    perc_loss = ResNetPerceptualLoss(device)
    n_params = sum(p.numel() for p in sr.parameters())
    print(f"SRNet64 (64ch) parameters: {n_params:,}", flush=True)

    epochs = 90
    batch_size = 64
    base_lr = 1.2e-3
    min_lr = 1.5e-5
    optimizer = torch.optim.AdamW(sr.parameters(), lr=base_lr, weight_decay=1e-4)
    n_data = y_all.shape[0]
    global_step = 0

    for epoch in range(1, epochs + 1):
        qat_on = epoch > epochs // 2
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
            x32 = make_degraded_32(y64)

            pred64 = sr(x32)
            l1 = F.l1_loss(pred64, y64)
            pl = perc_loss(pred64, y64)
            loss = l1 + 0.15 * pl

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

        if epoch % 15 == 0 or epoch == 1 or epoch == epochs:
            print(f"[v15-SR64-64ch] Epoch {epoch:3d}/{epochs} | l1={tot_l1/steps:.4f} | perc={tot_p/steps:.4f} | qat={qat_on} | lr={lr:.5f}", flush=True)

    # Recalibrate BN stats
    ema_sr.train()
    for m in ema_sr.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    with torch.no_grad():
        for _ in range(150):
            idx = torch.randint(0, n_data, (64,), device=device)
            _ = ema_sr(make_degraded_32(y_all[idx]))
    ema_sr.eval()

    torch.save({"model": ema_sr.state_dict(), "channels": 64}, "out/sr64_v15_64ch.pt")
    print("Saved out/sr64_v15_64ch.pt", flush=True)

    # Generate 64x64 previews for v15 U-Net (40 & 50 DDIM steps x cfg 2.0 & 2.5)
    ckpt = torch.load("out/persian_unet386_v15.pt", map_location="cpu", weights_only=False)
    unet = TinyUNet386(
        time_dim=64,
        channels=tuple(ckpt["channels"]),
        residual=bool(ckpt["residual"]),
        use_bot_attn=bool(ckpt.get("use_bot_attn", True)),
        attn_dim=int(ckpt.get("attn_dim", 64)),
    ).to(device)
    unet.load_state_dict(ckpt["model"])
    unet.eval()
    for steps in [40, 50]:
        for w in [2.0, 2.5]:
            imgs32 = ddim_sample(unet, 16, ckpt["alphas_cumprod"], device, steps=steps, cfg_scale=w, target_class=1)
            x32_t = (torch.from_numpy(imgs32).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
            with torch.no_grad():
                x64_t = ema_sr(x32_t)
            imgs64 = ((x64_t.clamp(-1, 1) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
            fname = f"out/v15_64_s{steps}_cfg_{str(w).replace('.', '_')}.png"
            save_grid_64(imgs64, fname, cols=4, scale=2)
            print(f"Saved {fname}", flush=True)


if __name__ == "__main__":
    main()
