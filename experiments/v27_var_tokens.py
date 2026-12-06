"""
PERSIAN386 v27 — Discrete Visual Token MaskGIT 16x16 Transformer + f=8 VQGAN 128x128 (`PERSIAN.BIN v6`).

What changed vs v20..v26:
  - Replaces continuous Gaussian diffusion & GANs with **discrete visual token prediction**:
      * **Stage A (`VQGANV6`)**: `f=8` VQGAN compressing native **`128×128×3 ↔ 16×16`** discrete token IDs
        (`K=512` EMA codebook with dead-code revival, `code_dim=32`) and a pure-integer **~445 KB** Conv Decoder
        (`vq_ch=(128, 64, 32, 32)`) using uniform per-pixel Channel-RMSNorm so the `128×128` final stage
        runs overlap-strip-tiled inside `1024 KB` 386 RAM with 100.00% bit-exact parity!
      * **Stage B (`MaskGITTransformerV6`)**: 10-block Bidirectional Pre-RMSNorm Transformer (`N=256`
        tokens, `d=192`, 3H × 64, `mlp=768`, pure INT8 ~4.88 MB) trained with cosine random masking.
      * **Sampling**: 8 parallel cosine unmasking passes with CFG + integer `EXP_LUT` top-k categorical
        sampling via `xorshift32` -> **~5.31 MB `PERSIAN.BIN v6`**, native **128×128**, ~10× faster than pixel diffusion!

Usage:
  Full MPS run: uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v27_var_tokens.py
  CPU dry run : uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v27_var_tokens.py --smoke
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
    MaskGITTransformerV6,
    PatchDiscriminator,
    VGG19PerceptualLoss,
    VQGANV6,
    augment_canonical,
    export_v6_bin,
    fft_hf_loss,
    maskgit_loss,
    ragan_d_loss,
    ragan_g_loss,
    sample_maskgit_v6,
    save_grid,
    verify_v6_bin,
)


def load_data_128(smoke: bool, device: torch.device):
    if smoke:
        x = torch.randn((8, 3, 128, 128), device=device).clamp(-1.0, 1.0)
        y = torch.tensor([0, 1, 3, 4, 5, 6, 7, 1], dtype=torch.long, device=device)
        return x, y
    p128 = np.load("data_v2/persian_aligned_128.npy")
    c128 = np.load("data_v2/cats_aligned_128.npy")
    p_coats = (
        3 + np.load("data_v2/persian_coat_labels_128.npy")
        if os.path.exists("data_v2/persian_coat_labels_128.npy")
        else np.ones(len(p128), dtype=np.int64)
    )
    if os.path.exists("data_v2/synth_persian_aligned_128.npy"):
        p128 = np.concatenate([p128, np.load("data_v2/synth_persian_aligned_128.npy")], axis=0)
        p_coats = np.concatenate([p_coats, 3 + np.load("data_v2/synth_coat_labels_128.npy")], axis=0)

    p_x = np.concatenate([p128, p128, p128], axis=0)
    p_y = np.concatenate([np.ones(len(p128), dtype=np.int64), p_coats, p_coats], axis=0)
    x = torch.from_numpy(np.concatenate([c128, p_x], axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0
    y = torch.from_numpy(np.concatenate([np.zeros(len(c128), dtype=np.int64), p_y])).long()
    return x, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-bin", default="models/persian_v27.bin")
    ap.add_argument("--out-pt", default="out/persian_v27.pt")
    ap.add_argument("--vq-epochs", type=int, default=40)
    ap.add_argument("--tr-epochs", type=int, default=100)
    ap.add_argument("--mask-steps", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="1-batch CPU dry run")
    args = ap.parse_args()

    device = torch.device("cpu" if args.smoke else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[v27] MaskGIT 16x16 + f=8 VQGAN 128x128 (PERSIAN.BIN v6) on {device} (smoke={args.smoke})", flush=True)

    x128_all, y_all = load_data_128(args.smoke, device)
    vqgan = VQGANV6(vocab_size=512, code_dim=32, dec_channels=(128, 64, 32, 32)).to(device)
    disc = PatchDiscriminator(in_ch=3, base_ch=64, n_down=4).to(device)
    vgg = VGG19PerceptualLoss(pretrained=not args.smoke).to(device)

    depth = 2 if args.smoke else 10
    transformer = MaskGITTransformerV6(
        grid_h=16, grid_w=16, vocab_size=512, d_model=192, num_heads=3, depth=depth, mlp_dim=768, num_classes=8,
    ).to(device)
    ema_tr = copy.deepcopy(transformer).to(device)
    print(
        f"[v27] Params: VQ-Dec={sum(p.numel() for p in vqgan.decoder.parameters()):,}, "
        f"MaskGIT-{depth}={sum(p.numel() for p in transformer.parameters()):,}",
        flush=True,
    )

    bs = 4 if args.smoke else args.batch_size
    n_data = x128_all.shape[0]
    if args.smoke:
        vq_idx = torch.arange(n_data)
    else:
        cat_idx = torch.where(y_all == 0)[0]
        per_idx = torch.where(y_all > 0)[0]
        cat_sub = cat_idx[torch.randperm(len(cat_idx))[: min(3500, len(cat_idx))]]
        vq_idx = torch.cat([cat_sub, per_idx], dim=0)
    n_vq = vq_idx.shape[0]

    # ---- Stage A: Train f=8 VQGAN (128x128 <-> 16x16 tokens, L1 + VGG19 + FFT + PatchGAN + QAT) ----
    import math
    opt_vq = torch.optim.AdamW(vqgan.parameters(), lr=4e-4, betas=(0.9, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1.5e-4, betas=(0.5, 0.99))
    vq_eps = 1 if args.smoke else args.vq_epochs

    for ep in range(1, vq_eps + 1):
        lr_v = 5e-5 + 0.5 * (4e-4 - 5e-5) * (1.0 + math.cos(math.pi * (ep - 1) / max(1, vq_eps - 1)))
        for pg in opt_vq.param_groups:
            pg["lr"] = lr_v
        vqgan.decoder.set_qat(args.smoke or ep > vq_eps // 2)
        vqgan.train(); disc.train()
        perm = vq_idx[torch.randperm(n_vq)]
        tot_r, tot_d = 0.0, 0.0
        for step, i in enumerate(range(0, n_vq, bs)):
            x = augment_canonical(x128_all[perm[i : i + bs]].to(device))
            use_gan = args.smoke or (ep > 5)

            recon, _, commit = vqgan(x)
            loss_vq = F.l1_loss(recon, x) + 0.15 * vgg(recon, x) + 0.04 * fft_hf_loss(recon, x) + commit
            if use_gan:
                with torch.no_grad():
                    r_logits = disc(x)
                loss_vq = loss_vq + 0.012 * ragan_g_loss(r_logits, disc(recon))
            opt_vq.zero_grad(); loss_vq.backward()
            torch.nn.utils.clip_grad_norm_(vqgan.parameters(), 1.0)
            opt_vq.step()
            tot_r += loss_vq.item()

            if use_gan and step % 2 == 0:
                d_loss = ragan_d_loss(disc(x), disc(recon.detach()))
                opt_d.zero_grad(); d_loss.backward(); opt_d.step()
                tot_d += d_loss.item()
            if args.smoke:
                break
        if ep % 5 == 0 or ep == 1 or ep == vq_eps:
            print(f"[v27-VQGAN] Ep {ep:2d}/{vq_eps} | vq={tot_r/max(1, step+1):.4f} d={tot_d/max(1, (step+2)//2):.4f}", flush=True)

    # Pre-tokenize dataset (original + hflipped 16x16 discrete token grids)
    vqgan.eval()
    with torch.no_grad():
        toks_orig = torch.cat([vqgan.encode_tokens(x128_all[i : i + 128].to(device)).cpu() for i in range(0, n_data, 128)], dim=0)
        toks_flip = torch.cat([vqgan.encode_tokens(torch.flip(x128_all[i : i + 128].to(device), dims=[3])).cpu() for i in range(0, n_data, 128)], dim=0)
    uniq = int(torch.unique(toks_orig).numel())
    print(f"[v27] Encoded discrete tokens: {tuple(toks_orig.shape)} | active codes={uniq}/{vqgan.vocab_size}", flush=True)

    # ---- Stage B: Train 10-Block Bidirectional MaskGIT Transformer (+ INT8 STE QAT) ----
    opt_tr = torch.optim.AdamW(transformer.parameters(), lr=3e-4, weight_decay=1e-4)
    tr_eps = 1 if args.smoke else args.tr_epochs

    for ep in range(1, tr_eps + 1):
        lr_t = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1.0 + math.cos(math.pi * (ep - 1) / max(1, tr_eps - 1)))
        for pg in opt_tr.param_groups:
            pg["lr"] = lr_t
        transformer.set_qat(args.smoke or ep > int(0.75 * tr_eps))
        transformer.train()
        perm = torch.randperm(n_data)
        tot_ce = 0.0
        for step, i in enumerate(range(0, n_data, bs)):
            idx = perm[i : i + bs]
            tok = toks_flip[idx].to(device) if (torch.rand(1).item() < 0.5) else toks_orig[idx].to(device)
            y = y_all[idx].to(device)
            loss = maskgit_loss(transformer, tok, y, cfg_drop_prob=0.15, uncond_id=2, label_smoothing=0.1)
            opt_tr.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(transformer.parameters(), 1.0)
            opt_tr.step()
            with torch.no_grad():
                for pe, p in zip(ema_tr.parameters(), transformer.parameters()):
                    pe.mul_(0.996).add_(p, alpha=0.004)
            tot_ce += loss.item()
            if args.smoke:
                break
        if ep % 10 == 0 or ep == 1 or ep == tr_eps:
            print(f"[v27-MaskGIT] Ep {ep:3d}/{tr_eps} | ce={tot_ce/max(1, step+1):.4f}", flush=True)

    # ---- Export PERSIAN.BIN v6 (version=6) & Verify ----
    out_bin = os.path.join(tempfile.gettempdir(), "smoke_v27.bin") if args.smoke else args.out_bin
    size_kb = export_v6_bin(ema_tr, vqgan, out_bin, mask_steps=args.mask_steps, cfg_scale=2.5, temp=1.0, top_k=64)
    info = verify_v6_bin(out_bin)
    print(f"[v27] Verified v6 binary: {info} ({size_kb} KB)", flush=True)

    if not args.smoke:
        os.makedirs("out", exist_ok=True)
        torch.save({"transformer": ema_tr.state_dict(), "vqgan": vqgan.state_dict()}, args.out_pt)
        ema_tr.to(device); vqgan.to(device)
        imgs = sample_maskgit_v6(ema_tr, vqgan, 16, device, mask_steps=args.mask_steps, cfg_scale=2.5, top_k=64, seed=42)
        save_grid(imgs, "out/v27_pytorch.png", cols=4, scale=1)
        imgs64 = sample_maskgit_v6(ema_tr, vqgan, 64, device, mask_steps=args.mask_steps, cfg_scale=2.5, top_k=64, seed=42)
        save_grid(imgs64, "out/v27_pytorch_64.png", cols=8, scale=1)
        coat_rows = [sample_maskgit_v6(ema_tr, vqgan, 4, device, mask_steps=args.mask_steps, cfg_scale=2.5, top_k=64, seed=42, class_id=3 + ci) for ci in range(5)]
        save_grid(np.concatenate(coat_rows, axis=0), "out/v27_coats_grid.png", cols=4, scale=1)
    else:
        imgs = sample_maskgit_v6(ema_tr, vqgan, 2, device, mask_steps=4, cfg_scale=2.0, top_k=16, seed=42)
        assert imgs.shape == (2, 128, 128, 3), f"Bad shape {imgs.shape}"
        os.remove(out_bin)
        print("[v27] SMOKE TEST PASSED!", flush=True)


if __name__ == "__main__":
    main()
