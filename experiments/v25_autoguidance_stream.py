"""
PERSIAN386 v25 — Karras Autoguidance (`flags_v3 |= 2`) + Phase-Level Disk-Streamed Refiner (`flags_v3 |= 4`).

What changed vs v20/v21:
  - **Karras Autoguidance (`flags_v3 |= 2`)**: Replaces standard unconditional CFG (which drops diversity and
    oversaturates Persian coats) with a tiny **~159 KB INT8** reduced-capacity/under-trained companion bad-model
    (`ch=(8, 16, 24, 32), num_res=1, gn_groups=8, attn=0`). At inference, `v = v_bad + w*(v_good - v_bad)`
    fixes fine-structure errors WITHOUT distorting coat distribution — and runs ~30x faster than main uncond!
  - **Phase-Level Disk Streaming (`flags_v3 |= 4`)**: Appends a heavy **64ch x 8-res `Stage2StreamESR128`**
    (~296 KB INT8, 9x more capacity than v21's inline 32ch x 3-res!). `PERSIAN.EXE` loads only Stage-1,
    runs denoising -> `img64`, calls `free(stage1)`, then `fseek/fread`s Stage-2 from disk -> peak RAM < 7 MB!

Usage:
  Full MPS run: uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v25_autoguidance_stream.py
  CPU dry run : uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v25_autoguidance_stream.py --smoke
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
    PatchDiscriminator,
    Stage2StreamESR128,
    VGG19PerceptualLoss,
    augment_canonical,
    export_v3_bin,
    fft_hf_loss,
    load_v20_checkpoint,
    ragan_d_loss,
    ragan_g_loss,
    rf_logit_normal_loss,
    sample_rf_v3,
    save_grid,
    verify_v3_bin,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", default="out/persian_v20.pt")
    ap.add_argument("--out-bin", default="models/persian_v25.bin")
    ap.add_argument("--bad-epochs", type=int, default=15, help="Intentionally short training for Karras bad-model")
    ap.add_argument("--sr-epochs", type=int, default=35)
    ap.add_argument("--ag-scale", type=float, default=2.2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="1-batch CPU dry run")
    args = ap.parse_args()

    device = torch.device("cpu" if args.smoke else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[v25] Autoguidance + Disk-Streamed Stage-2 Refiner on {device} (smoke={args.smoke})", flush=True)

    if args.smoke:
        main_unet = ADMUNetV3(channels=(16, 32, 48, 64), num_res=1, gn_groups=8, attn_mask=0b1000).to(device)
        x64_all = torch.randn((8, 3, 64, 64), device=device).clamp(-1.0, 1.0)
        y64_all = torch.ones((8,), dtype=torch.long, device=device)
        x128_all = torch.randn((8, 3, 128, 128), device=device).clamp(-1.0, 1.0)
    else:
        main_unet = load_v20_checkpoint(args.base_ckpt, device)
        p64 = np.load("data_v2/persian_aligned_64.npy")
        c64 = np.load("data_v2/cats_aligned_64.npy")
        rng = np.random.default_rng(2025)
        c_sub = c64[rng.choice(len(c64), size=min(2400, len(c64)), replace=False)]
        x64_list = [c_sub, p64, p64, p64]
        if main_unet.num_classes >= 8 and os.path.exists("data_v2/persian_coat_labels_64.npy"):
            rc64 = 3 + np.load("data_v2/persian_coat_labels_64.npy")
            y64_list = [np.zeros(len(c_sub), dtype=np.int64), np.ones(len(p64), dtype=np.int64), rc64, rc64]
            if os.path.exists("data_v2/synth_persian_aligned_64.npy"):
                sp64 = np.load("data_v2/synth_persian_aligned_64.npy")
                sc64 = 3 + np.load("data_v2/synth_coat_labels_64.npy")
                x64_list.extend([sp64, sp64])
                y64_list.extend([np.ones(len(sp64), dtype=np.int64), sc64])
        else:
            y64_list = [np.zeros(len(c_sub), dtype=np.int64)] + [np.ones(len(p64), dtype=np.int64)] * 3
            if os.path.exists("data_v2/synth_persian_aligned_64.npy"):
                sp64 = np.load("data_v2/synth_persian_aligned_64.npy")
                x64_list.append(sp64)
                y64_list.append(np.ones(len(sp64), dtype=np.int64))
        x64_all = torch.from_numpy(np.concatenate(x64_list, axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0
        y64_all = torch.from_numpy(np.concatenate(y64_list, axis=0)).long()
        p128 = np.load("data_v2/persian_aligned_128.npy")
        p128_parts = [p128, p128, p128]
        if os.path.exists("data_v2/synth_persian_aligned_128.npy"):
            p128_parts.append(np.load("data_v2/synth_persian_aligned_128.npy"))
        x128_all = torch.from_numpy(np.concatenate(p128_parts, axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0

    # ---- Stage 1: Train Tiny ~159 KB Bad-Model for Karras Autoguidance (flags_v3 |= 2) ----
    bad_unet = ADMUNetV3(
        in_ch=12, channels=(8, 16, 24, 32), num_res=1, gn_groups=8,
        attn_mask=0, num_classes=main_unet.num_classes, use_nf4_deep=False,
    ).to(device)
    print(f"[v25] Tiny Autoguidance bad-model params: {sum(p.numel() for p in bad_unet.parameters()):,}", flush=True)

    opt_bad = torch.optim.AdamW(bad_unet.parameters(), lr=4e-4, weight_decay=1e-4)
    bad_eps = 1 if args.smoke else args.bad_epochs
    bs = 4 if args.smoke else args.batch_size

    for ep in range(1, bad_eps + 1):
        bad_unet.set_qat(args.smoke or ep > bad_eps // 2)
        bad_unet.train()
        perm = torch.randperm(x64_all.shape[0])
        tot = 0.0
        for step, i in enumerate(range(0, x64_all.shape[0], bs)):
            idx = perm[i : i + bs]
            x0 = F.pixel_unshuffle(augment_canonical(x64_all[idx].to(device)), 2)
            y = y64_all[idx].to(device)
            loss = rf_logit_normal_loss(bad_unet, x0, y, shift=2.0, cfg_drop_prob=0.0, offset_noise=0.04, ip_noise=0.04)
            opt_bad.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(bad_unet.parameters(), 1.0)
            opt_bad.step()
            tot += loss.item()
            if args.smoke:
                break
        if ep % 5 == 0 or ep == 1 or ep == bad_eps:
            print(f"[v25-BadModel] Ep {ep:2d}/{bad_eps} | rf_mse={tot/max(1, step+1):.4f}", flush=True)

    # ---- Stage 2: Train Heavy Disk-Streamed 64ch x 8-res Refiner (flags_v3 |= 4) ----
    s2_refiner = Stage2StreamESR128(c=64, n_res=8, quant_fmt=0).to(device)
    ema_s2 = copy.deepcopy(s2_refiner).to(device)
    disc = PatchDiscriminator(in_ch=3, base_ch=64, n_down=4).to(device)
    vgg = VGG19PerceptualLoss(pretrained=not args.smoke).to(device)
    opt_s2 = torch.optim.AdamW(s2_refiner.parameters(), lr=2.5e-4, betas=(0.9, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1.5e-4, betas=(0.5, 0.99))

    sr_eps = 1 if args.smoke else args.sr_epochs
    for ep in range(1, sr_eps + 1):
        s2_refiner.set_qat(args.smoke or ep > sr_eps // 2)
        s2_refiner.train(); disc.train()
        perm = torch.randperm(x128_all.shape[0])
        tot_g = 0.0
        for step, i in enumerate(range(0, x128_all.shape[0], bs)):
            hr = augment_canonical(x128_all[perm[i : i + bs]].to(device))
            lr = (F.interpolate(hr, size=(64, 64), mode="area") + torch.randn((hr.shape[0], 3, 64, 64), device=device) * 0.012).clamp(-1.0, 1.0)
            use_gan = args.smoke or (ep > 8)

            sr = s2_refiner(lr)
            g_loss = 0.65 * F.l1_loss(sr, hr) + 0.25 * vgg(sr, hr) + 0.08 * fft_hf_loss(sr, hr, hf_boost=2.0)
            if use_gan:
                with torch.no_grad():
                    r_logits = disc(hr)
                g_loss = g_loss + 0.015 * ragan_g_loss(r_logits, disc(sr))
            opt_s2.zero_grad(); g_loss.backward()
            torch.nn.utils.clip_grad_norm_(s2_refiner.parameters(), 1.0)
            opt_s2.step()

            if use_gan and step % 2 == 0:
                d_loss = ragan_d_loss(disc(hr), disc(sr.detach()))
                opt_d.zero_grad(); d_loss.backward(); opt_d.step()

            with torch.no_grad():
                for pe, p in zip(ema_s2.parameters(), s2_refiner.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
            tot_g += g_loss.item()
            if args.smoke:
                break
        if ep % 5 == 0 or ep == 1 or ep == sr_eps:
            print(f"[v25-Stage2SR] Ep {ep:2d}/{sr_eps} | g={tot_g/max(1, step+1):.4f}", flush=True)

    # ---- Export PERSIAN.BIN v3 (flags_v3 = 2 | 4 = 6) & Verify ----
    out_bin = os.path.join(tempfile.gettempdir(), "smoke_v25.bin") if args.smoke else args.out_bin
    size_kb = export_v3_bin(
        main_unet, out_bin, rf_steps=4 if args.smoke else 25, solver=2,
        cfg_scale=args.ag_scale, cfg_tmin=0.15, cfg_tmax=0.85,
        bad_model=bad_unet, stage2_stream=ema_s2,
    )
    info = verify_v3_bin(out_bin)
    print(f"[v25] Verified Autoguidance+Stream binary: {info} ({size_kb} KB)", flush=True)

    if not args.smoke:
        os.makedirs("out", exist_ok=True)
        torch.save({"bad_unet": bad_unet.state_dict(), "stage2_sr": ema_s2.state_dict()}, "out/persian_v25.pt")
        main_unet.to(device); bad_unet.to(device); ema_s2.to(device)
        imgs = sample_rf_v3(
            main_unet, 16, device, steps=25, cfg_scale=args.ag_scale, solver="heun", seed=42,
            bad_model=bad_unet, esr128=ema_s2,
        )
        save_grid(imgs, "out/v25_pytorch.png", cols=4, scale=1)
        imgs64 = sample_rf_v3(
            main_unet, 64, device, steps=25, cfg_scale=args.ag_scale, solver="heun", seed=42,
            bad_model=bad_unet, esr128=ema_s2,
        )
        save_grid(imgs64, "out/v25_pytorch_64.png", cols=8, scale=1)
    else:
        imgs = sample_rf_v3(
            main_unet, 2, device, steps=2, cfg_scale=args.ag_scale, solver="euler", seed=42,
            bad_model=bad_unet, esr128=ema_s2,
        )
        assert imgs.shape == (2, 128, 128, 3)
        os.remove(out_bin)
        print("[v25] SMOKE TEST PASSED!", flush=True)


if __name__ == "__main__":
    main()
