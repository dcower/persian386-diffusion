"""
PERSIAN386 v22 — Real + RealVisXL Studio Synthetic + 8-Class Coat-Color Conditioning (128x128).

What changed vs v20/v21:
  - Expands `v20`'s 3-class `ADMUNetV3` to `num_classes=8` (`0=cat`, `1=persian_any`, `2=uncond`,
    `3=white/cream`, `4=ginger/golden`, `5=silver/gray`, `6=black/smoke`, `7=calico/bicolor/tabby`)
    so users on MS-DOS and the browser CRT can pick a Persian cat's coat color on demand!
  - Mixes 1,202 real aligned Persians + ~2,000+ RealVisXL-Lightning aligned studio Persians
    (`data_v2/synth_persian_aligned_64.npy`) with 30% coat->persian_any dropout and 15% CFG dropout,
    warm-started from `out/persian_v20.pt` + NF4-blk36/INT8 STE QAT.
  - Also fine-tunes `LateESRGAN128` (`out/esr128_v21.pt`) on the expanded 3,000+ 128x128 Persian set
    -> `models/persian_v22.bin` (`version=3`, `num_classes=8`, `flags_v3=1`, 128x128!).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from persian import (
    LateESRGAN128,
    PatchDiscriminator,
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

COAT_NAMES = ["white", "ginger", "silver", "black", "calico"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v20-ckpt", default="out/persian_v20.pt")
    ap.add_argument("--v21-esr", default="out/esr128_v21.pt")
    ap.add_argument("--out-pt", default="out/persian_v22.pt")
    ap.add_argument("--out-esr", default="out/esr128_v22.pt")
    ap.add_argument("--out-bin", default="models/persian_v22.bin")
    ap.add_argument("--unet-epochs", type=int, default=65)
    ap.add_argument("--esr-epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if args.smoke else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[v22] Real+Synth 8-Class Coat-Conditioned RF + 128x128 ESRGAN on {device}", flush=True)

    # 1. Load v20 U-Net and expand class_emb from 3 -> 8 (classes 3..7 initialized from class 1 = persian)
    model = load_v20_checkpoint(args.v20_ckpt, device)
    model.expand_classes(8)
    ema_model = copy.deepcopy(model).to(device)

    # 2. Load real + synthetic 64x64 Persians with coat labels (0..4 -> class_id 3..7) + real general cats (0)
    real_p64 = np.load("data_v2/persian_aligned_64.npy")
    real_coats64 = np.load("data_v2/persian_coat_labels_64.npy")  # 0..4
    real_c64 = np.load("data_v2/cats_aligned_64.npy")

    synth_p64_path = "data_v2/synth_persian_aligned_64.npy"
    synth_coats64_path = "data_v2/synth_coat_labels_64.npy"
    has_synth = os.path.exists(synth_p64_path) and os.path.exists(synth_coats64_path)

    rng = np.random.default_rng(2022)
    c_mix = real_c64[rng.choice(len(real_c64), size=min(1200, len(real_c64)), replace=False)]

    # Balance real Persians (3x) + synthetic studio Persians (2x) + 1200 general cats
    x_list = [c_mix, real_p64, real_p64, real_p64]
    y_list = [
        np.zeros(len(c_mix), dtype=np.int64),
        3 + real_coats64,
        3 + real_coats64,
        3 + real_coats64,
    ]
    n_synth64 = 0
    if has_synth:
        sp64 = np.load(synth_p64_path)
        sc64 = np.load(synth_coats64_path)
        n_synth64 = len(sp64)
        x_list.extend([sp64, sp64])
        y_list.extend([3 + sc64, 3 + sc64])
    print(f"[v22] 64x64 training mix: real_persians={len(real_p64)} (x3), synth_persians={n_synth64} (x2), cats={len(c_mix)}", flush=True)

    x64_all = (torch.from_numpy(np.concatenate(x_list, axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    y64_all = torch.from_numpy(np.concatenate(y_list, axis=0)).long().to(device)
    n_data = x64_all.shape[0]

    # 3. Fine-tune 8-class ADMUNetV3 with NF4-blk36/INT8 QAT + hierarchical class dropout
    #    (30% coat 3..7 -> 1 [persian_any] so default class 1 stays super diverse, 15% -> 2 [uncond] for CFG)
    model.set_qat(True)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    epochs_u = 1 if args.smoke else args.unet_epochs
    bs = 8 if args.smoke else args.batch_size
    grad_accum = 1 if args.smoke else 2
    last_rf_mse = 0.0

    for ep in range(1, epochs_u + 1):
        lr = 1.0e-5 + 0.5 * (1.5e-4 - 1.0e-5) * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs_u - 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        perm = torch.randperm(n_data, device=device)
        tot, steps = 0.0, 0
        opt.zero_grad()
        for step_idx, i in enumerate(range(0, n_data, bs)):
            idx = perm[i : i + bs]
            x0_img = augment_canonical(x64_all[idx])
            x0 = F.pixel_unshuffle(x0_img, 2)
            y = y64_all[idx].clone()
            # Hierarchical dropout: 30% of specific coats (3..7) -> generic Persian (1)
            is_coat = y >= 3
            drop_to_any = is_coat & (torch.rand_like(y.float()) < 0.30)
            y[drop_to_any] = 1
            # 15% full CFG dropout -> uncond (2)
            y[torch.rand_like(y.float()) < 0.15] = 2

            loss = rf_logit_normal_loss(model, x0, y, shift=2.0, cfg_drop_prob=0.0, offset_noise=0.04, ip_noise=0.04)
            (loss / grad_accum).backward()
            if (step_idx + 1) % grad_accum == 0 or (i + bs) >= n_data:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                with torch.no_grad():
                    for pe, p in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(0.996).add_(p, alpha=0.004)
            tot += loss.item(); steps += 1
            if args.smoke:
                break
        last_rf_mse = tot / max(1, steps)
        if ep % 10 == 0 or ep == 1 or ep == epochs_u:
            print(f"[v22-UNet-8Class] Ep {ep:2d}/{epochs_u} | rf_mse={last_rf_mse:.4f} | lr={lr:.5f}", flush=True)

    model.set_qat(False)
    ema_model.eval()
    if not args.smoke:
        torch.save(
            {"model": ema_model.state_dict(), "channels": ema_model.channels, "num_res": ema_model.num_res,
             "gn_groups": ema_model.gn_groups, "attn_mask": ema_model.attn_mask, "num_classes": 8},
            args.out_pt,
        )

    # 4. Polish LateESRGAN128 on real + synthetic 128x128 studio Persians!
    esr = LateESRGAN128(c=32, n_res=3, quant_fmt=0).to(device)
    if os.path.exists(args.v21_esr):
        esr.load_state_dict(torch.load(args.v21_esr, map_location="cpu", weights_only=False)["esr128"])
    ema_esr = copy.deepcopy(esr).to(device)

    p128_real = np.load("data_v2/persian_aligned_128.npy")
    sp128_path = "data_v2/synth_persian_aligned_128.npy"
    if os.path.exists(sp128_path):
        p128_synth = np.load(sp128_path)
        hr_arr = np.concatenate([p128_real, p128_real, p128_synth], axis=0)
        print(f"[v22] 128x128 ESR polish: real={len(p128_real)} (x2) + synth={len(p128_synth)} = {len(hr_arr)}", flush=True)
    else:
        hr_arr = np.concatenate([p128_real] * 3, axis=0)
    x128_all = torch.from_numpy(hr_arr).float().permute(0, 3, 1, 2) / 127.5 - 1.0

    disc = PatchDiscriminator(in_ch=3, base_ch=64, n_down=4).to(device)
    vgg = VGG19PerceptualLoss(pretrained=not args.smoke).to(device)
    opt_g = torch.optim.AdamW(esr.parameters(), lr=1.5e-4, betas=(0.9, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1.0e-4, betas=(0.5, 0.99))
    esr.set_qat(True)
    epochs_esr = 1 if args.smoke else args.esr_epochs
    for ep in range(1, epochs_esr + 1):
        esr.train(); disc.train()
        perm = torch.randperm(x128_all.shape[0])
        tot_g, tot_d = 0.0, 0.0
        for step, i in enumerate(range(0, x128_all.shape[0], bs)):
            hr = augment_canonical(x128_all[perm[i : i + bs]].to(device))
            lr = (F.interpolate(hr, size=(64, 64), mode="area") + torch.randn((hr.shape[0], 3, 64, 64), device=device) * 0.012).clamp(-1.0, 1.0)
            if step % 2 == 0:
                with torch.no_grad():
                    sr_d = esr(lr)
                d_loss = ragan_d_loss(disc(hr), disc(sr_d))
                opt_d.zero_grad(); d_loss.backward(); opt_d.step()
                tot_d += d_loss.item()
            sr = esr(lr)
            with torch.no_grad():
                r_logits = disc(hr)
            g_loss = 0.75 * F.l1_loss(sr, hr) + 0.25 * vgg(sr, hr) + 0.06 * fft_hf_loss(sr, hr, hf_boost=1.8) + 0.008 * ragan_g_loss(r_logits, disc(sr))
            opt_g.zero_grad(); g_loss.backward()
            torch.nn.utils.clip_grad_norm_(esr.parameters(), 1.0)
            opt_g.step()
            with torch.no_grad():
                for pe, p in zip(ema_esr.parameters(), esr.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
            tot_g += g_loss.item()
            if args.smoke:
                break
        if ep % 3 == 0 or ep == 1 or ep == epochs_esr:
            print(f"[v22-ESR128] Ep {ep:2d}/{epochs_esr} | g={tot_g/max(1, step+1):.4f} d={tot_d/max(1, (step+2)//2):.4f}", flush=True)

    ema_esr.set_qat(False); ema_esr.eval()
    if not args.smoke:
        torch.save({"esr128": ema_esr.state_dict()}, args.out_esr)

    # 5. Export PERSIAN.BIN v3 (num_classes=8, flags_v3=1) & sample 16 + 64 + 5-coat showcase!
    import tempfile
    out_bin = os.path.join(tempfile.gettempdir(), "smoke_v22.bin") if args.smoke else args.out_bin
    size_kb = export_v3_bin(ema_model, out_bin, rf_steps=25, shift=2.0, solver=2, cfg_scale=2.5, cfg_tmin=0.15, cfg_tmax=0.85, esr128=ema_esr)
    info = verify_v3_bin(out_bin)
    print(f"[v22] Verified binary: {info} ({size_kb} KB)", flush=True)
    if args.smoke:
        ema_model.to(device); ema_esr.to(device)
        imgs2 = sample_rf_v3(ema_model, 2, device, steps=2, cfg_scale=2.5, solver="euler", seed=42, class_id=3, esr128=ema_esr)
        assert imgs2.shape == (2, 128, 128, 3)
        os.remove(out_bin)
        print("[v22] SMOKE TEST PASSED!", flush=True)

    if not args.smoke:
        ema_model.to(device); ema_esr.to(device)
        imgs16 = sample_rf_v3(ema_model, 16, device, steps=25, cfg_scale=2.5, solver="heun", seed=42, class_id=1, esr128=ema_esr)
        save_grid(imgs16, "out/v22_pytorch.png", cols=4, scale=1)
        imgs64 = sample_rf_v3(ema_model, 64, device, steps=25, cfg_scale=2.5, solver="heun", seed=42, class_id=1, esr128=ema_esr)
        save_grid(imgs64, "out/v22_pytorch_64.png", cols=8, scale=1)
        # 5-coat showcase: 5 rows (white, ginger, silver, black, calico) x 4 seeds!
        coat_rows = []
        for ci in range(5):
            coat_rows.append(sample_rf_v3(ema_model, 4, device, steps=25, cfg_scale=2.5, solver="heun", seed=42, class_id=3 + ci, esr128=ema_esr))
        save_grid(np.concatenate(coat_rows, axis=0), "out/v22_coats_grid.png", cols=4, scale=1)
        shutil.copyfile(args.out_bin, "PERSIAN.BIN")
        n_params = sum(p.numel() for p in ema_model.parameters()) + sum(p.numel() for p in ema_esr.parameters())
        ram_kb = int(round(size_kb + 992))
        with open("metrics.json") as f:
            m = json.load(f)
        m["iterations"] = [it for it in m["iterations"] if it["id"] != "v22"]
        m["iterations"].append({
            "id": "v22",
            "title": "Real + RealVisXL Studio Synthetic + 8-Class Coat Control (128x128)",
            "date": "2026-12-05",
            "resolution": 128,
            "params": n_params,
            "bin_kb": size_kb,
            "ram_kb": ram_kb,
            "epochs": 244,
            "final_loss": round(last_rf_mse, 4),
            "notes": f"8-class coat-conditioned 128x128 Persian generator (PERSIAN.BIN v3, num_classes=8, flags_v3=1, {size_kb} KB, ~{ram_kb} KB / 8 MB RAM): fine-tuned v20+v21 on 1,202 real aligned Persians + {n_synth64} RealVisXL-Lightning aligned & ViT-gated studio Persians with selectable white/ginger/silver/black/calico coats in DOS & WASM!",
            "pytorch_img": "out/v22_pytorch.png",
            "pytorch_img_64": "out/v22_pytorch_64.png",
            "c_int8_img": "out/v22_c_int8.png",
            "c_int8_img_64": "out/v22_c_int8_64.png",
        })
        with open("metrics.json", "w") as f:
            json.dump(m, f, indent=2); f.write("\n")
        print(f"[v22] DONE! params={n_params:,} bin_kb={size_kb} ram_kb={ram_kb}", flush=True)


if __name__ == "__main__":
    main()
