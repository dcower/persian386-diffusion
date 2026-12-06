"""
PERSIAN386 v24 — f=4 Bounded GAN-VAE + 11-Block 16x16x4 Latent Rectified Flow DiT (`PERSIAN.BIN v4`).

What changed vs v20..v23 (`ADMUNetV3`, `version=3`):
  - Replaces the spatial U-Net with a **true Latent Diffusion Transformer (DiT)** (`version=4`):
      * **Stage 1 (`LatentGANVAE`)**: compresses 64x64x3 <-> 16x16x4 with bounded `z = 4*tanh(raw/4)`
        (exact Q4.11 range `[-4, +4]`, zero KL variance explosion!) and a pure-integer **~374 KB**
        Conv Decoder (`ch=(112, 64, 32)`, `gn_groups=16`, Bilinear 2x upsample + optional 128x128 tail).
      * **Stage 2 (`LatentDiTV4`)**: 11-block Latent DiT (`patch=2` -> `N=64` tokens, `d=192`, 3 heads x 64,
        `mlp_dim=768`, RMSNorm + GELU + AdaLN-Single) giving **global self-attention in every single layer**
        for rock-solid facial symmetry (eyes, nose, ears)!
      * Pure INT8 (`fmt=0`) DiT weights (~4.94 MB) + ~374 KB VAE Decoder = **~5.32 MB `PERSIAN.BIN v4`**!

Usage:
  Full MPS run: uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v24_latent_dit.py
  CPU dry run : uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v24_latent_dit.py --smoke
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
    LateESRGAN128,
    LatentDiTV4,
    LatentGANVAE,
    PatchDiscriminator,
    VGG19PerceptualLoss,
    augment_canonical,
    export_v4_bin,
    fft_hf_loss,
    ragan_d_loss,
    ragan_g_loss,
    rf_logit_normal_loss,
    sample_rf_v4,
    save_grid,
    verify_v4_bin,
)


def load_data_64(smoke: bool, device: torch.device):
    if smoke:
        x = torch.randn((8, 3, 64, 64), device=device).clamp(-1.0, 1.0)
        y = torch.tensor([0, 1, 0, 1, 1, 0, 1, 1], dtype=torch.long, device=device)
        return x, y
    p64 = np.load("data_v2/persian_aligned_64.npy")
    c64 = np.load("data_v2/cats_aligned_64.npy")
    p_parts = [p64] * 4
    if os.path.exists("data_v2/synth_persian_aligned_64.npy"):
        sp64 = np.load("data_v2/synth_persian_aligned_64.npy")
        p_parts.extend([sp64, sp64])
    p_up = np.concatenate(p_parts, axis=0)
    x = torch.from_numpy(np.concatenate([c64, p_up], axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0
    y = torch.from_numpy(np.concatenate([np.zeros(len(c64), dtype=np.int64), np.ones(len(p_up), dtype=np.int64)])).long()
    return x, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-bin", default="models/persian_v24.bin")
    ap.add_argument("--esr128-ckpt", default="out/esr128_v21.pt", help="Optional 128x128 tail (flags_v4=1)")
    ap.add_argument("--vae-epochs", type=int, default=35)
    ap.add_argument("--dit-epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--smoke", action="store_true", help="1-batch CPU dry run")
    args = ap.parse_args()

    device = torch.device("cpu" if args.smoke else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[v24] f=4 GAN-VAE + 11-Block Latent DiT on {device} (smoke={args.smoke})", flush=True)

    x64_all, y_all = load_data_64(args.smoke, device)
    vae = LatentGANVAE(latent_c=4, dec_channels=(112, 64, 32), gn_groups=16).to(device)
    disc = PatchDiscriminator(in_ch=3, base_ch=64, n_down=3).to(device)
    vgg = VGG19PerceptualLoss(pretrained=not args.smoke).to(device)

    dit = LatentDiTV4(
        latent_h=16, latent_w=16, latent_c=4, patch_size=2,
        d_model=192, num_heads=3, depth=11, mlp_dim=768, num_classes=3,
    ).to(device)
    ema_dit = copy.deepcopy(dit).to(device)
    print(
        f"[v24] Params: VAE-Dec={sum(p.numel() for p in vae.decoder.parameters()):,}, "
        f"DiT-11={sum(p.numel() for p in dit.parameters()):,}",
        flush=True,
    )

    bs = 4 if args.smoke else args.batch_size
    n_data = x64_all.shape[0]
    # Subsample general cats for Stage 1 VAE so VGG19+PatchGAN converges in ~5 min (Stage 2 DiT uses ALL 22k!)
    if args.smoke:
        vae_idx = torch.arange(n_data)
    else:
        cat_idx = torch.where(y_all == 0)[0]
        per_idx = torch.where(y_all == 1)[0]
        cat_sub = cat_idx[torch.randperm(len(cat_idx))[: min(3500, len(cat_idx))]]
        vae_idx = torch.cat([cat_sub, per_idx], dim=0)
    n_vae = vae_idx.shape[0]

    # ---- Stage 1: Train f=4 Bounded GAN-VAE (L1 + VGG19 + FFT + PatchGAN + Decoder QAT) ----
    import math
    opt_vae = torch.optim.AdamW(vae.parameters(), lr=4e-4, betas=(0.9, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1.5e-4, betas=(0.5, 0.99))
    vae_eps = 1 if args.smoke else args.vae_epochs

    for ep in range(1, vae_eps + 1):
        lr_v = 5e-5 + 0.5 * (4e-4 - 5e-5) * (1.0 + math.cos(math.pi * (ep - 1) / max(1, vae_eps - 1)))
        for pg in opt_vae.param_groups:
            pg["lr"] = lr_v
        vae.decoder.set_qat(args.smoke or ep > vae_eps // 2)
        vae.train(); disc.train()
        perm = vae_idx[torch.randperm(n_vae)]
        tot_r, tot_l1, tot_d = 0.0, 0.0, 0.0
        for step, i in enumerate(range(0, n_vae, bs)):
            x = augment_canonical(x64_all[perm[i : i + bs]].to(device))
            use_gan = args.smoke or (ep > 4)

            recon, z = vae(x, noise_std=0.02)
            # Mild latent L2 reg keeps z well-centered in [-2, +2] for Rectified Flow
            l1_val = F.l1_loss(recon, x)
            loss_rec = (
                l1_val
                + 0.15 * vgg(recon, x)
                + 0.04 * fft_hf_loss(recon, x)
                + 1e-4 * z.pow(2).mean()
            )
            if use_gan:
                with torch.no_grad():
                    r_logits = disc(x)
                loss_rec = loss_rec + 0.012 * ragan_g_loss(r_logits, disc(recon))
            opt_vae.zero_grad(); loss_rec.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt_vae.step()
            tot_r += loss_rec.item(); tot_l1 += l1_val.item()

            if use_gan and step % 2 == 0:
                d_loss = ragan_d_loss(disc(x), disc(recon.detach()))
                opt_d.zero_grad(); d_loss.backward(); opt_d.step()
                tot_d += d_loss.item()
            if args.smoke:
                break
        if ep % 3 == 0 or ep == 1 or ep == vae_eps:
            print(f"[v24-VAE] Ep {ep:2d}/{vae_eps} | l1={tot_l1/max(1, step+1):.4f} rec={tot_r/max(1, step+1):.4f} d={tot_d/max(1, (step+2)//2):.4f}", flush=True)

    # Encode full dataset to 16x16x4 latents (tiny: 20k x 1024 fp16 = ~40 MB RAM!)
    vae.eval()
    with torch.no_grad():
        latents = [vae.encode(x64_all[i : i + 256].to(device)).cpu() for i in range(0, n_data, 256)]
        z_all = torch.cat(latents, dim=0)
    print(f"[v24] Encoded latents: {tuple(z_all.shape)} range=[{z_all.min():.2f}, {z_all.max():.2f}]", flush=True)

    # ---- Stage 2: Train 11-Block Latent Rectified Flow DiT (+ INT8 STE QAT) ----
    import math
    opt_dit = torch.optim.AdamW(dit.parameters(), lr=3e-4, weight_decay=1e-4)
    dit_eps = 1 if args.smoke else args.dit_epochs

    for ep in range(1, dit_eps + 1):
        lr_d = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1.0 + math.cos(math.pi * (ep - 1) / max(1, dit_eps - 1)))
        for pg in opt_dit.param_groups:
            pg["lr"] = lr_d
        dit.set_qat(args.smoke or ep > int(0.75 * dit_eps))
        dit.train()
        perm = torch.randperm(n_data)
        tot_loss = 0.0
        for step, i in enumerate(range(0, n_data, bs)):
            idx = perm[i : i + bs]
            z0 = z_all[idx].to(device)
            if torch.rand(1).item() < 0.5:
                z0 = torch.flip(z0, dims=[3])
            y = y_all[idx].to(device)

            loss = rf_logit_normal_loss(dit, z0, y, shift=2.0, cfg_drop_prob=0.15, offset_noise=0.04, ip_noise=0.03)
            opt_dit.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
            opt_dit.step()

            with torch.no_grad():
                for pe, p in zip(ema_dit.parameters(), dit.parameters()):
                    pe.mul_(0.996).add_(p, alpha=0.004)
            tot_loss += loss.item()
            if args.smoke:
                break
        if ep % 10 == 0 or ep == 1 or ep == dit_eps:
            print(f"[v24-DiT] Ep {ep:3d}/{dit_eps} | rf_mse={tot_loss/max(1, step+1):.4f}", flush=True)

    # ---- Export PERSIAN.BIN v4 (version=4) & Verify Exact Byte Layout ----
    esr128 = None
    if not args.smoke and os.path.exists(args.esr128_ckpt):
        esr128 = LateESRGAN128(c=32, n_res=3).to(device)
        esr128.load_state_dict(torch.load(args.esr128_ckpt, map_location=device, weights_only=False)["esr128"])

    out_bin = os.path.join(tempfile.gettempdir(), "smoke_v24.bin") if args.smoke else args.out_bin
    size_kb = export_v4_bin(ema_dit, vae.decoder, out_bin, rf_steps=4 if args.smoke else 25, solver=2, cfg_scale=2.5, esr128=esr128)
    info = verify_v4_bin(out_bin)
    print(f"[v24] Verified v4 binary: {info} ({size_kb} KB)", flush=True)

    if not args.smoke:
        os.makedirs("out", exist_ok=True)
        torch.save({"dit": ema_dit.state_dict(), "vae": vae.state_dict()}, "out/persian_v24.pt")
        ema_dit.to(device); vae.decoder.to(device)
        if esr128 is not None:
            esr128.to(device)
        imgs = sample_rf_v4(ema_dit, vae.decoder, 16, device, steps=25, cfg_scale=2.5, solver="heun", seed=42, esr128=esr128)
        save_grid(imgs, "out/v24_pytorch.png", cols=4, scale=1 if esr128 else 2)
        imgs64 = sample_rf_v4(ema_dit, vae.decoder, 64, device, steps=25, cfg_scale=2.5, solver="heun", seed=42, esr128=esr128)
        save_grid(imgs64, "out/v24_pytorch_64.png", cols=8, scale=1 if esr128 else 2)
    else:
        imgs = sample_rf_v4(ema_dit, vae.decoder, 2, device, steps=2, cfg_scale=2.0, solver="euler", seed=42)
        assert imgs.shape == (2, 64, 64, 3)
        os.remove(out_bin)
        print("[v24] SMOKE TEST PASSED!", flush=True)


if __name__ == "__main__":
    main()
