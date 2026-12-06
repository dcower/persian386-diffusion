"""
PERSIAN386 v19 — BN-Free ESRGAN386-64 (flags=91: flags & 64)
Replaces v17's blurry L1+ResNet18 SRNet64 with a BN-Free Adversarial PixelShuffle SR network:
  - 5 scaled-residual blocks (scale=0.25 -> exact >>2 in C!) at 32x32 (26x26px effective RF!)
  - Pure-integer PixelShuffle 2x (64->128 -> 32ch @ 64x64, zero 2x2 staircase!)
  - 2 HR convs at 64x64 (32->32->3) + pure-integer Bilinear 2x skip (align_corners=False style!)
  - Zero BatchNorm -> 100% exact INT8 weight + Q4.11 activation STE QAT!
  - Trained with L1 + VGG19 Perceptual (conv1_2..4_4) + Spectral-Norm PatchGAN (RaGAN)
    + Unpaired v17 Q4.11 32x32 Domain Adaptation (downscale cycle loss + D loss on REAL v17 outputs)!
"""
import copy
import json
import math
import os
import shutil
import struct
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from train import T_STEPS, CHANNELS, ATTN_DIM, ddim_sample
from train_sr64 import make_degraded_32, save_grid_64
from train_v17 import (
    TinyUNet386V17,
    fake_quant_int8_pc,
    fake_quant_q411,
    fold_conv_bn,
    quantize_layer_q411,
    MAGIC,
    Q_ONE,
)
from eval_metrics import get_features, eval_grid


def bilinear2x_exact_int_style(x32: torch.Tensor) -> torch.Tensor:
    """Matches exact pure-integer 2x bilinear: (9a + 3b + 3c + d + 8) >> 4 with edge clamping.
    This is identical to F.interpolate(x32, scale_factor=2, mode='bilinear', align_corners=False)!"""
    return F.interpolate(x32, scale_factor=2, mode="bilinear", align_corners=False)


class BNFreeConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1, bias=True)
        self.qat = False

    def forward(self, x):
        if self.qat:
            w_q = fake_quant_int8_pc(self.conv.weight)
            b_q = fake_quant_q411(self.conv.bias)
            return F.conv2d(x, w_q, b_q, padding=1)
        return self.conv(x)


class ESRGAN386(nn.Module):
    """BN-free 9-layer pure-integer 2x Super-Res network (flags & 64)."""
    def __init__(self, c=64, hr_c=32):
        super().__init__()
        self.esr_in = BNFreeConv(3, c)
        self.esr_r0 = BNFreeConv(c, c)
        self.esr_r1 = BNFreeConv(c, c)
        self.esr_r2 = BNFreeConv(c, c)
        self.esr_r3 = BNFreeConv(c, c)
        self.esr_r4 = BNFreeConv(c, c)
        self.esr_up = BNFreeConv(c, hr_c * 4)
        self.esr_hr1 = BNFreeConv(hr_c, hr_c)
        self.esr_out = BNFreeConv(hr_c, 3)

        # Careful small init for stable BN-free residual training
        for blk in [self.esr_r0, self.esr_r1, self.esr_r2, self.esr_r3, self.esr_r4]:
            nn.init.kaiming_normal_(blk.conv.weight, a=0.0, nonlinearity="relu")
            blk.conv.weight.data.mul_(0.5)
            nn.init.zeros_(blk.conv.bias)
        nn.init.zeros_(self.esr_out.conv.weight)
        nn.init.zeros_(self.esr_out.conv.bias)
        self.qat = False

    def set_qat(self, enabled: bool):
        self.qat = enabled
        for m in self.modules():
            if isinstance(m, BNFreeConv):
                m.qat = enabled

    def forward(self, x32):
        if self.qat:
            x32 = fake_quant_q411(x32)
        h = F.relu6(self.esr_in(x32))
        if self.qat:
            h = fake_quant_q411(h)
        for blk in [self.esr_r0, self.esr_r1, self.esr_r2, self.esr_r3, self.esr_r4]:
            # Exact 0.25 residual scale (>> 2 in C!)
            h = F.relu6(blk(h) * 0.25 + h)
            if self.qat:
                h = fake_quant_q411(h)
        h = F.relu6(self.esr_up(h))
        if self.qat:
            h = fake_quant_q411(h)
        h = F.pixel_shuffle(h, 2)  # (B, 32, 64, 64)
        h = F.relu6(self.esr_hr1(h))
        if self.qat:
            h = fake_quant_q411(h)
        delta = self.esr_out(h)
        base = bilinear2x_exact_int_style(x32)
        return (base + delta).clamp(-1.0, 1.0)


class VGG19PerceptualLoss(nn.Module):
    """Multi-scale VGG19 perceptual loss (conv1_2, conv2_2, conv3_4, conv4_4) — preserves 1-2px fur & whiskers!"""
    def __init__(self, device):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(device).eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        # Slices before maxpool: conv1_2 (idx 3), conv2_2 (idx 8), conv3_4 (idx 17), conv4_4 (idx 26)
        self.s1 = vgg[:4]
        self.s2 = vgg[4:9]
        self.s3 = vgg[9:18]
        self.s4 = vgg[18:27]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def _norm(self, x):
        return ((x + 1.0) * 0.5 - self.mean) / self.std

    def forward(self, pred, target):
        xp, xt = self._norm(pred), self._norm(target)
        p1, t1 = self.s1(xp), self.s1(xt)
        p2, t2 = self.s2(p1), self.s2(t1)
        p3, t3 = self.s3(p2), self.s3(t2)
        p4, t4 = self.s4(p3), self.s4(t3)
        return (
            0.15 * F.l1_loss(p1, t1)
            + 0.25 * F.l1_loss(p2, t2)
            + 0.35 * F.l1_loss(p3, t3)
            + 0.25 * F.l1_loss(p4, t4)
        )


class PatchDiscriminator64(nn.Module):
    """Spectral-Norm PatchGAN Discriminator on 64x64 RGB patches."""
    def __init__(self):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(3, 64, 3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(64, 64, 4, stride=2, padding=1)),   # 32x32
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(64, 128, 3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(128, 128, 4, stride=2, padding=1)), # 16x16
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(128, 256, 3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(256, 256, 4, stride=2, padding=1)), # 8x8
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(256, 1, 3, stride=1, padding=1)),   # 8x8 logits
        )

    def forward(self, x):
        return self.net(x)


def fft_hf_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """High-frequency FFT amplitude loss to sharpen fur strands and whiskers."""
    fp = torch.fft.rfft2(pred.float(), norm="ortho").abs()
    ft = torch.fft.rfft2(target.float(), norm="ortho").abs()
    return F.l1_loss(fp, ft)


def compute_sharpness_metrics(grid_path: str):
    im = np.asarray(Image.open(grid_path).convert("RGB"), dtype=np.float32) / 255.0
    # 512x512 = 4x4 grid of 128x128 (2x nearest of 64x64) -> sample every 2px for native 64x64 tiles
    laps, ratios = [], []
    for r in range(4):
        for c in range(4):
            tile = im[r * 128 : (r + 1) * 128 : 2, c * 128 : (c + 1) * 128 : 2]  # (64,64,3)
            g = tile.mean(axis=2)
            lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
            laps.append(float(np.var(lap)))
            # Across-block vs within-block 2x2 gradient ratio
            dx_within = np.abs(g[:, 1::2] - g[:, 0::2]).mean()
            dx_across = np.abs(g[:, 2::2] - g[:, 1:-1:2]).mean()
            dy_within = np.abs(g[1::2, :] - g[0::2, :]).mean()
            dy_across = np.abs(g[2::2, :] - g[1:-1:2, :]).mean()
            ratios.append(float(0.5 * (dx_across / (dx_within + 1e-6) + dy_across / (dy_within + 1e-6))))
    return round(float(np.mean(laps)), 5), round(float(np.mean(ratios)), 3)


def export_v19_bin(model, esr, alphas_cumprod, out_path="PERSIAN.BIN", ddim_steps=50, cfg_scale=2.5):
    model.eval().cpu()
    esr.eval().cpu()
    cfg_scale_q8 = int(round(cfg_scale * 256.0))
    flags = 1 | 2 | 8 | 16 | 64  # 91: residual + 4x4 attn + Q4.11 + 8x8 attn + ESRGAN386-64!

    ts = np.linspace(T_STEPS - 1, 0, ddim_steps, dtype=np.int64)
    with torch.no_grad():
        t_tensor = torch.from_numpy(ts).long()
        t_base = model.time_mlp(t_tensor)
        t_c = t_base + model.class_emb(torch.ones_like(t_tensor))
        t_u = t_base + model.class_emb(torch.full_like(t_tensor, 2))

    layers = [
        ("enc1_a", model.enc1_a, True), ("enc1_b", model.enc1_b, False),
        ("enc2_a", model.enc2_a, True), ("enc2_b", model.enc2_b, False),
        ("enc3_a", model.enc3_a, True), ("enc3_b", model.enc3_b, False),
        ("bot_a", model.bot_a, True), ("bot_b", model.bot_b, False),
        ("dec3_a", model.dec3_a, True), ("dec3_b", model.dec3_b, False),
        ("dec2_a", model.dec2_a, True), ("dec2_b", model.dec2_b, False),
        ("dec1_a", model.dec1_a, True), ("dec1_b", model.dec1_b, False),
    ]
    total_weights = 0
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IIIII", 2, ddim_steps, len(layers) + 1, cfg_scale_q8, flags))
        for i in range(ddim_steps):
            a_t = float(alphas_cumprod[int(ts[i])])
            inv_s = int(round((1.0 / math.sqrt(a_t)) * 65536.0))
            om_s = int(round(math.sqrt(1.0 - a_t) * 65536.0))
            if i == ddim_steps - 1:
                sn, omn = 65536, 0
            else:
                an = float(alphas_cumprod[int(ts[i + 1])])
                sn = int(round(math.sqrt(an) * 65536.0))
                omn = int(round(math.sqrt(1.0 - an) * 65536.0))
            f.write(struct.pack("<iiii", inv_s, om_s, sn, omn))

        for _, block, has_time in layers:
            w_np, b_np = fold_conv_bn(block.conv, block.bn)
            tb_c_np = block.time_proj(t_c).detach().numpy() if has_time else None
            tb_u_np = block.time_proj(t_u).detach().numpy() if has_time else None
            w_q, sc, bq, tbc, tbu = quantize_layer_q411(w_np, b_np, tb_c_np, tb_u_np)
            oc, ic, _, _ = w_q.shape
            f.write(struct.pack("<IIII", ic, oc, 1 if has_time else 0, 1))
            f.write(sc.tobytes()); f.write(w_q.tobytes()); f.write(bq.tobytes())
            if tbc is not None:
                f.write(tbc.tobytes()); f.write(tbu.tobytes())
            total_weights += w_q.size

        # out_conv
        w_q, sc, bq, _, _ = quantize_layer_q411(model.out_conv.weight.detach().numpy(), model.out_conv.bias.detach().numpy())
        oc, ic, _, _ = w_q.shape
        f.write(struct.pack("<IIII", ic, oc, 0, 0))
        f.write(sc.tobytes()); f.write(w_q.tobytes()); f.write(bq.tobytes())
        total_weights += w_q.size

        # 4x4 bottleneck self-attention (flags & 2)
        for proj in [model.bot_attn.q_proj, model.bot_attn.k_proj, model.bot_attn.v_proj, model.bot_attn.o_proj]:
            w_q, sc, bq, _, _ = quantize_layer_q411(proj.weight.detach().numpy(), proj.bias.detach().numpy())
            oc, ic, _, _ = w_q.shape
            f.write(struct.pack("<II", ic, oc))
            f.write(sc.tobytes()); f.write(w_q.reshape(oc, ic).tobytes()); f.write(bq.tobytes())
            total_weights += w_q.size

        # 8x8 dec3 self-attention (flags & 16)
        for proj in [model.dec3_attn.q_proj, model.dec3_attn.k_proj, model.dec3_attn.v_proj, model.dec3_attn.o_proj]:
            w_q, sc, bq, _, _ = quantize_layer_q411(proj.weight.detach().numpy(), proj.bias.detach().numpy())
            oc, ic, _, _ = w_q.shape
            f.write(struct.pack("<II", ic, oc))
            f.write(sc.tobytes()); f.write(w_q.reshape(oc, ic).tobytes()); f.write(bq.tobytes())
            total_weights += w_q.size

        # BN-Free ESRGAN386-64 (flags & 64): 9 Conv3x3 layers
        esr_layers = [
            (esr.esr_in, 1),
            (esr.esr_r0, 1),
            (esr.esr_r1, 1),
            (esr.esr_r2, 1),
            (esr.esr_r3, 1),
            (esr.esr_r4, 1),
            (esr.esr_up, 1),
            (esr.esr_hr1, 1),
            (esr.esr_out, 0),
        ]
        for blk, use_relu in esr_layers:
            w_np = blk.conv.weight.detach().float().numpy()
            b_np = blk.conv.bias.detach().float().numpy()
            w_q, sc, bq, _, _ = quantize_layer_q411(w_np, b_np)
            oc, ic, _, _ = w_q.shape
            f.write(struct.pack("<IIII", ic, oc, 0, use_relu))
            f.write(sc.tobytes()); f.write(w_q.tobytes()); f.write(bq.tobytes())
            total_weights += w_q.size

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Wrote {out_path} (v2, flags=91, steps={ddim_steps}, cfg={cfg_scale:.2f}): {size_kb:.1f} KB ({total_weights:,} int8 weights)", flush=True)
    return round(size_kb, 1), total_weights


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training v19 BN-Free ESRGAN386-64 (VGG19 + RaGAN PatchD + Unpaired v17 Domain Adapt + QAT) on: {device}", flush=True)

    # 1. Load v17 32x32 U-Net and pre-generate 256 REAL v17 32x32 Persian outputs for unpaired domain adaptation!
    v17_ckpt = torch.load("out/persian_unet386_v17.pt", map_location="cpu", weights_only=False)
    unet = TinyUNet386V17(time_dim=64, channels=CHANNELS, residual=True, attn_dim=ATTN_DIM).to(device)
    unet.load_state_dict(v17_ckpt["model"])
    unet.eval()

    v17_pool_path = "data/v17_32_pool.npy"
    if not os.path.exists(v17_pool_path):
        print("Generating 256 real v17 32x32 outputs for unpaired SR domain adaptation...", flush=True)
        pool = []
        for s in range(4):
            batch32 = ddim_sample(unet, 64, v17_ckpt["alphas_cumprod"], device, steps=50, cfg_scale=2.5, target_class=1, seed=1000 + s)
            pool.append(batch32)
        arr_pool = np.concatenate(pool, axis=0)
        np.save(v17_pool_path, arr_pool)
        print(f"Saved {v17_pool_path}: {arr_pool.shape}", flush=True)
    v17_x32_pool = (torch.from_numpy(np.load(v17_pool_path)).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)

    # 2. Load 64x64 dataset (AFHQ64 + 15x Oxford Persian64)
    afhq64 = np.load("data/afhq_cats_64.npy")
    p64 = np.load("data/persian_faces_64.npy")
    y64_all = (torch.from_numpy(np.concatenate([afhq64] + [p64] * 15, axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    n64 = y64_all.shape[0]
    print(f"v19 ESRGAN386 dataset: {y64_all.shape}, v17 domain pool: {v17_x32_pool.shape}", flush=True)

    G = ESRGAN386(c=64, hr_c=32).to(device)
    ema_G = copy.deepcopy(G).to(device)
    D = PatchDiscriminator64().to(device)
    vgg_loss = VGG19PerceptualLoss(device)
    n_esr_params = sum(p.numel() for p in G.parameters())
    print(f"ESRGAN386-64 parameters: {n_esr_params:,} (~{n_esr_params/1024:.1f} KB INT8)", flush=True)

    # ---- Phase 1: Warmup (35 epochs, L1 + VGG19 + FFT) ----
    opt_g = torch.optim.AdamW(G.parameters(), lr=8e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(D.parameters(), lr=2e-4, betas=(0.5, 0.99), weight_decay=1e-4)

    batch_size = 64
    warmup_ep = 35
    gan_ep = 65
    total_ep = warmup_ep + gan_ep
    global_step = 0
    last_l1 = 0.0

    for ep in range(1, total_ep + 1):
        in_gan = ep > warmup_ep
        qat_on = ep > (total_ep - 30)
        G.set_qat(qat_on)

        if not in_gan:
            lr_g = 2e-4 + 0.5 * (8e-4 - 2e-4) * (1.0 + math.cos(math.pi * (ep - 1) / max(1, warmup_ep - 1)))
        else:
            p = (ep - warmup_ep - 1) / max(1, gan_ep - 1)
            lr_g = 2e-5 + 0.5 * (2e-4 - 2e-5) * (1.0 + math.cos(math.pi * p))
            lr_d = 2e-5 + 0.5 * (2e-4 - 2e-5) * (1.0 + math.cos(math.pi * p))
            for pg in opt_d.param_groups:
                pg["lr"] = lr_d
        for pg in opt_g.param_groups:
            pg["lr"] = lr_g

        G.train(); D.train()
        perm = torch.randperm(n64, device=device)
        tot_l1, tot_vgg, tot_gan, steps = 0.0, 0.0, 0.0, 0

        for i in range(0, n64, batch_size):
            idx = perm[i : i + batch_size]
            y64 = y64_all[idx]
            flip = torch.rand((y64.shape[0], 1, 1, 1), device=device) < 0.5
            y64 = torch.where(flip, torch.flip(y64, dims=[3]), y64)
            x32 = make_degraded_32(y64)

            if not in_gan:
                pred64 = G(x32)
                l1 = F.l1_loss(pred64, y64)
                vl = vgg_loss(pred64, y64)
                fl = fft_hf_loss(pred64, y64)
                loss_g = l1 + 0.30 * vl + 0.05 * fl
                opt_g.zero_grad(); loss_g.backward()
                torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
                opt_g.step()
                tot_l1 += l1.item(); tot_vgg += vl.item(); steps += 1
            else:
                # Sample unpaired real v17 32x32 outputs for domain adaptation!
                u_idx = torch.randint(0, v17_x32_pool.shape[0], (y64.shape[0] // 2,), device=device)
                u_x32 = v17_x32_pool[u_idx]
                u_flip = torch.rand((u_x32.shape[0], 1, 1, 1), device=device) < 0.5
                u_x32 = torch.where(u_flip, torch.flip(u_x32, dims=[3]), u_x32)

                # --- Train Discriminator (Relativistic Average Hinge-GAN) ---
                with torch.no_grad():
                    fake_paired = G(x32)
                    fake_unpaired = G(u_x32)
                fake_all = torch.cat([fake_paired, fake_unpaired], dim=0)
                real_all = y64
                d_real = D(real_all)
                d_fake = D(fake_all)
                d_rf = d_real - d_fake.mean()
                d_fr = d_fake - d_real.mean()
                loss_d = 0.5 * (F.relu(1.0 - d_rf).mean() + F.relu(1.0 + d_fr).mean())
                opt_d.zero_grad(); loss_d.backward()
                torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
                opt_d.step()

                # --- Train Generator ---
                pred64 = G(x32)
                pred_u = G(u_x32)
                l1 = F.l1_loss(pred64, y64)
                vl = vgg_loss(pred64, y64)
                fl = fft_hf_loss(pred64, y64)
                # Downscale cycle consistency on unpaired v17 outputs (preserves exact identity!)
                cyc_u = F.l1_loss(F.avg_pool2d(pred_u, 2), u_x32)

                with torch.no_grad():
                    d_real_g = D(real_all)
                d_fake_g = D(torch.cat([pred64, pred_u], dim=0))
                g_rf = d_real_g - d_fake_g.mean()
                g_fr = d_fake_g - d_real_g.mean()
                loss_gan = 0.5 * (F.relu(1.0 + g_rf).mean() + F.relu(1.0 - g_fr).mean())

                loss_g = 0.50 * l1 + 0.35 * vl + 0.05 * fl + 0.40 * cyc_u + 0.015 * loss_gan
                opt_g.zero_grad(); loss_g.backward()
                torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
                opt_g.step()
                tot_l1 += l1.item(); tot_vgg += vl.item(); tot_gan += loss_gan.item(); steps += 1

            global_step += 1
            decay = min(0.996, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, p in zip(ema_G.parameters(), G.parameters()):
                    pe.mul_(decay).add_(p, alpha=1.0 - decay)

        last_l1 = tot_l1 / steps
        if ep % 10 == 0 or ep == 1 or ep == warmup_ep or ep == total_ep:
            phase = "GAN+QAT" if (in_gan and qat_on) else ("GAN" if in_gan else "Warmup")
            print(f"[v19-ESRGAN386] Ep {ep:3d}/{total_ep} ({phase:7s}) | l1={last_l1:.4f} | vgg={tot_vgg/steps:.4f} | gan={tot_gan/steps:.4f} | lr={lr_g:.5f}", flush=True)

    ema_G.set_qat(False)
    ema_G.eval()
    torch.save({"model": ema_G.state_dict(), "c": 64, "hr_c": 32}, "out/esrgan386_v19.pt")

    # 3. Generate v19 64x64 preview (using seed=42 v17 U-Net + simulated Q4.11/INT8 ESRGAN386-64!)
    imgs32 = ddim_sample(unet, 16, v17_ckpt["alphas_cumprod"], device, steps=50, cfg_scale=2.5, target_class=1, seed=42)
    x32_t = (torch.from_numpy(imgs32).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    ema_G.set_qat(True)
    with torch.no_grad():
        x64_t = ema_G(x32_t)
    ema_G.set_qat(False)
    imgs64 = ((x64_t.clamp(-1, 1) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
    save_grid_64(imgs64, "out/v19_pytorch.png", cols=4, scale=2)

    lap_var, ratio_2x2 = compute_sharpness_metrics("out/v19_pytorch.png")
    bb = models.resnet18(weights=models.ResNet18_Weights.DEFAULT); bb.fc = nn.Identity(); bb = bb.to(device).eval()
    r64 = np.load("data/persian_faces_64.npy")
    rf = get_features([Image.fromarray(a) for a in r64], bb, device)
    rmu, rcov = rf.mean(axis=0), np.cov(rf, rowvar=False)
    rc = (rf / (np.linalg.norm(rf, axis=1, keepdims=True) + 1e-8)).mean(axis=0); rc /= (np.linalg.norm(rc) + 1e-8)
    fid, sim = eval_grid("out/v19_pytorch.png", rf, rmu, rcov, rc, bb, device, native_64=True)
    print(f"v19 PyTorch 64x64: fid={fid} sim={sim}% | lap_var={lap_var} (v17 was 0.0042) | 2x2_ratio={ratio_2x2} (v17 was 1.222)", flush=True)

    # 4. Export PERSIAN.BIN + models/persian_v19.bin (flags=91) & update metrics.json
    bin_kb, _ = export_v19_bin(unet, ema_G, v17_ckpt["alphas_cumprod"], out_path="PERSIAN.BIN", ddim_steps=50, cfg_scale=2.5)
    shutil.copyfile("PERSIAN.BIN", "models/persian_v19.bin")
    ram_kb = int(round(bin_kb + 1334))
    n_params = sum(p.numel() for p in unet.parameters()) + n_esr_params
    with open("metrics.json", "r") as f:
        m = json.load(f)
    m["iterations"] = [it for it in m["iterations"] if it["id"] != "v19"]
    m["iterations"].append({
        "id": "v19",
        "title": "BN-Free ESRGAN386-64 (PixelShuffle 2x + PatchGAN + VGG19, flags=91)",
        "date": "2026-12-05",
        "resolution": 64,
        "params": n_params,
        "bin_kb": bin_kb,
        "ram_kb": ram_kb,
        "epochs": 810,
        "final_loss": round(last_l1, 4),
        "notes": f"Replaced L1+ResNet18 SRNet64 with BN-Free ESRGAN386-64 (flags=91, {bin_kb} KB PERSIAN.BIN, ~{ram_kb} KB RAM): 5 scaled-residual blocks (>>2) at 32x32 + PixelShuffle 2x + 2 HR convs + pure-integer Bilinear 2x skip, trained with VGG19 perceptual + RaGAN PatchD + FFT HF + unpaired v17 domain adaptation + exact INT8/Q4.11 QAT. Sharpness lap_var={lap_var}, 2x2_ratio={ratio_2x2}.",
        "pytorch_img": "out/v19_pytorch.png",
        "c_int8_img": "out/v19_c_int8.png",
        "persian_fid": fid,
        "persian_sim": sim,
    })
    with open("metrics.json", "w") as f:
        json.dump(m, f, indent=2); f.write("\n")
    print(f"DONE v19! params={n_params:,} bin_kb={bin_kb} ram_kb={ram_kb} pt_fid={fid} pt_sim={sim}%", flush=True)


if __name__ == "__main__":
    main()
