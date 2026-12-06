"""
PERSIAN386 v17 — 8MB Max-Memory + 8x8 Pure-Integer Self-Attention (flags=31) + Full INT8/Q4.11 QAT
Warm-starts from v15 (5.29M U-Net + 115K 64ch SRNet64), adds zero-init 8x8 self-attention after
dec3_b (224 <-> 64, +57 KB weights), fine-tunes both U-Net and SRNet64 with exact STE per-channel
INT8 weight + Q4.11 (Q_ONE=2048) activation QAT, exports flags=31 PERSIAN.BIN & models/persian_v17.bin,
and updates metrics.json.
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

from train import (
    T_STEPS,
    CHANNELS,
    USE_RESIDUAL,
    USE_BOT_ATTN,
    ATTN_DIM,
    NUM_CLASSES,
    cosine_beta_schedule,
    SinusoidalTimeEmb,
    BottleneckSelfAttn4x4,
    augment_batch,
    ddim_sample,
)
from train_sr64 import SRNet64, SRConvBNReLU6, ResNetPerceptualLoss, make_degraded_32, save_grid_64
from eval_metrics import get_features, eval_grid

MAGIC = b"PCAT386\x00"
Q_ONE = 2048.0  # Q4.11


def fake_quant_int8_pc(w: torch.Tensor) -> torch.Tensor:
    w_max = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
    scale = w_max / 127.0
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (w_q - w).detach()


def fake_quant_q411(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x * Q_ONE) / Q_ONE - x).detach()


class ConvBNReLU6Q411(nn.Module):
    def __init__(self, in_c, out_c, time_dim=None, residual=False):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1, bias=True)
        self.bn = nn.BatchNorm2d(out_c)
        self.time_proj = nn.Linear(time_dim, out_c) if time_dim is not None else None
        self.residual = residual and (in_c == out_c)
        self.qat = False

    def forward(self, x, t_emb=None):
        if self.qat:
            w_q = fake_quant_int8_pc(self.conv.weight)
            h = self.bn(F.conv2d(x, w_q, self.conv.bias, padding=1))
        else:
            h = self.bn(self.conv(x))
        if self.time_proj is not None and t_emb is not None:
            h = h + self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        if self.residual:
            h = h + x
        out = F.relu6(h)
        if self.qat:
            out = fake_quant_q411(out)
        return out


class SelfAttnQ411(BottleneckSelfAttn4x4):
    def __init__(self, channels, attn_dim=64):
        super().__init__(channels=channels, attn_dim=attn_dim)
        self.qat = False

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w
        if self.qat:
            q = F.conv2d(x, fake_quant_int8_pc(self.q_proj.weight), self.q_proj.bias).view(b, self.attn_dim, n)
            k = F.conv2d(x, fake_quant_int8_pc(self.k_proj.weight), self.k_proj.bias).view(b, self.attn_dim, n)
            v = F.conv2d(x, fake_quant_int8_pc(self.v_proj.weight), self.v_proj.bias).view(b, self.attn_dim, n)
        else:
            q = self.q_proj(x).view(b, self.attn_dim, n)
            k = self.k_proj(x).view(b, self.attn_dim, n)
            v = self.v_proj(x).view(b, self.attn_dim, n)
        scores = torch.bmm(q.transpose(1, 2), k) * (1.0 / math.sqrt(self.attn_dim))
        attn = F.softmax(scores, dim=-1)
        ctx = torch.bmm(v, attn.transpose(1, 2)).view(b, self.attn_dim, h, w)
        if self.qat:
            o = F.conv2d(ctx, fake_quant_int8_pc(self.o_proj.weight), self.o_proj.bias)
            return fake_quant_q411(F.relu6(x + o))
        return F.relu6(x + self.o_proj(ctx))


class TinyUNet386V17(nn.Module):
    def __init__(self, time_dim=64, channels=CHANNELS, residual=True, attn_dim=64):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.channels = channels
        self.residual = residual
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )
        self.class_emb = nn.Embedding(NUM_CLASSES, time_dim)
        self.enc1_a = ConvBNReLU6Q411(3, c1, time_dim, False)
        self.enc1_b = ConvBNReLU6Q411(c1, c1, None, residual)
        self.enc2_a = ConvBNReLU6Q411(c1, c2, time_dim, False)
        self.enc2_b = ConvBNReLU6Q411(c2, c2, None, residual)
        self.enc3_a = ConvBNReLU6Q411(c2, c3, time_dim, False)
        self.enc3_b = ConvBNReLU6Q411(c3, c3, None, residual)
        self.bot_a = ConvBNReLU6Q411(c3, c4, time_dim, False)
        self.bot_b = ConvBNReLU6Q411(c4, c4, None, residual)
        self.bot_attn = SelfAttnQ411(c4, attn_dim)
        self.dec3_a = ConvBNReLU6Q411(c4 + c3, c3, time_dim, False)
        self.dec3_b = ConvBNReLU6Q411(c3, c3, None, residual)
        self.dec3_attn = SelfAttnQ411(c3, attn_dim)  # NEW 8x8 pure-integer self-attention!
        self.dec2_a = ConvBNReLU6Q411(c3 + c2, c2, time_dim, False)
        self.dec2_b = ConvBNReLU6Q411(c2, c2, None, residual)
        self.dec1_a = ConvBNReLU6Q411(c2 + c1, c1, time_dim, False)
        self.dec1_b = ConvBNReLU6Q411(c1, c1, None, residual)
        self.out_conv = nn.Conv2d(c1, 3, 3, padding=1, bias=True)

    def set_qat(self, enabled: bool):
        for m in self.modules():
            if isinstance(m, (ConvBNReLU6Q411, SelfAttnQ411)):
                m.qat = enabled

    def forward(self, x, t, y=None):
        t_emb = self.time_mlp(t)
        if y is not None:
            t_emb = t_emb + self.class_emb(y)
        s1 = self.enc1_b(self.enc1_a(x, t_emb))
        h = F.avg_pool2d(s1, 2)
        s2 = self.enc2_b(self.enc2_a(h, t_emb))
        h = F.avg_pool2d(s2, 2)
        s3 = self.enc3_b(self.enc3_a(h, t_emb))
        h = F.avg_pool2d(s3, 2)
        h = self.bot_attn(self.bot_b(self.bot_a(h, t_emb)))
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.dec3_attn(self.dec3_b(self.dec3_a(torch.cat([h, s3], dim=1), t_emb)))
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.dec2_b(self.dec2_a(torch.cat([h, s2], dim=1), t_emb))
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.dec1_b(self.dec1_a(torch.cat([h, s1], dim=1), t_emb))
        return self.out_conv(h)


def fold_conv_bn(conv, bn):
    w = conv.weight.detach().float()
    b = conv.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    scale = gamma / torch.sqrt(var + bn.eps)
    return (w * scale.view(-1, 1, 1, 1)).cpu().numpy(), (beta + (b - mean) * scale).cpu().numpy()


def quantize_layer_q411(w_np, b_np, tb_c=None, tb_u=None):
    out_c = w_np.shape[0]
    w_q = np.zeros_like(w_np, dtype=np.int8)
    scale_q16 = np.zeros((out_c,), dtype=np.int32)
    for oc in range(out_c):
        w_max = max(float(np.max(np.abs(w_np[oc]))), 1e-8)
        w_q[oc] = np.clip(np.round(w_np[oc] * (127.0 / w_max)), -127, 127).astype(np.int8)
        scale_q16[oc] = int(round((w_max / 127.0) * 65536.0))
    b_q = np.round(b_np * Q_ONE).astype(np.int32)
    tb_c_q = np.clip(np.round(tb_c * Q_ONE), -32768, 32767).astype(np.int16) if tb_c is not None else None
    tb_u_q = np.clip(np.round(tb_u * Q_ONE), -32768, 32767).astype(np.int16) if tb_u is not None else None
    return w_q, scale_q16, b_q, tb_c_q, tb_u_q


def export_v17_bin(model, sr, alphas_cumprod, out_path="PERSIAN.BIN", ddim_steps=50, cfg_scale=2.5):
    model.eval().cpu()
    sr.eval().cpu()
    cfg_scale_q8 = int(round(cfg_scale * 256.0))
    flags = 31  # 1 (res) | 2 (4x4 attn) | 4 (64x64 SR) | 8 (Q4.11) | 16 (8x8 attn)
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

        for name, block, has_time in layers:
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

        # 64x64 SR refiner (flags & 4)
        for block in [sr.sr0, sr.sr1, sr.sr2, sr.sr3]:
            w_np, b_np = fold_conv_bn(block.conv, block.bn)
            w_q, sc, bq, _, _ = quantize_layer_q411(w_np, b_np)
            oc, ic, _, _ = w_q.shape
            f.write(struct.pack("<IIII", ic, oc, 0, 1))
            f.write(sc.tobytes()); f.write(w_q.tobytes()); f.write(bq.tobytes())
            total_weights += w_q.size
        w_q, sc, bq, _, _ = quantize_layer_q411(sr.sr4.weight.detach().numpy(), sr.sr4.bias.detach().numpy())
        oc, ic, _, _ = w_q.shape
        f.write(struct.pack("<IIII", ic, oc, 0, 0))
        f.write(sc.tobytes()); f.write(w_q.tobytes()); f.write(bq.tobytes())
        total_weights += w_q.size

        # NEW 8x8 dec3 self-attention (flags & 16) appended right after sr4!
        for proj in [model.dec3_attn.q_proj, model.dec3_attn.k_proj, model.dec3_attn.v_proj, model.dec3_attn.o_proj]:
            w_q, sc, bq, _, _ = quantize_layer_q411(proj.weight.detach().numpy(), proj.bias.detach().numpy())
            oc, ic, _, _ = w_q.shape
            f.write(struct.pack("<II", ic, oc))
            f.write(sc.tobytes()); f.write(w_q.reshape(oc, ic).tobytes()); f.write(bq.tobytes())
            total_weights += w_q.size

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Wrote {out_path} (v2, flags=31, steps={ddim_steps}, cfg={cfg_scale:.2f}): {size_kb:.1f} KB ({total_weights:,} int8 weights)", flush=True)
    return round(size_kb, 1), total_weights


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training v17 (8x8 Pure-Integer Self-Attention + Full STE INT8/Q4.11 QAT) on: {device}", flush=True)

    betas = cosine_beta_schedule(T_STEPS).to(device)
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    alphas_cumprod_np = alphas_cumprod.cpu().numpy()
    sqrt_ac = torch.sqrt(alphas_cumprod).view(-1, 1, 1, 1)
    sqrt_om_ac = torch.sqrt(1.0 - alphas_cumprod).view(-1, 1, 1, 1)

    # 1. Warm-start U-Net from v15 + zero-init 8x8 dec3_attn
    model = TinyUNet386V17(time_dim=64, channels=CHANNELS, residual=True, attn_dim=ATTN_DIM).to(device)
    v15_ckpt = torch.load("out/persian_unet386_v15.pt", map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(v15_ckpt["model"], strict=False)
    print(f"Warm-started v17 U-Net from v15 (new 8x8 attn keys={len(missing)}, unexpected={len(unexpected)})", flush=True)
    ema_model = copy.deepcopy(model).to(device)

    afhq = np.load("data/afhq_cats_36.npy")
    ox_cats = np.load("data/all_cats_xml_36.npy")
    p_all = np.load("data/persian_36.npy")
    p_xml = np.load("data/persian_xml_36.npy")
    p_mined = np.load("data/afhq_persian_mined_36.npy")[:250]
    gen_cats = np.concatenate([afhq, ox_cats], axis=0)
    persian_base = np.concatenate([p_all, p_xml, p_mined], axis=0)

    rng = np.random.default_rng(1717)
    gen_sub = gen_cats[rng.choice(len(gen_cats), size=600, replace=False)]
    persian_s = np.concatenate([persian_base] * 5, axis=0)  # 2,750
    x_s = (torch.from_numpy(np.concatenate([gen_sub, persian_s], axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    y_s = torch.from_numpy(np.concatenate([np.zeros(len(gen_sub), dtype=np.int64), np.ones(len(persian_s), dtype=np.int64)])).long().to(device)

    model.set_qat(True)
    epochs_u = 120
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=1e-4)
    n_data = x_s.shape[0]
    for ep in range(1, epochs_u + 1):
        lr = 2.0e-5 + 0.5 * (2.0e-4 - 2.0e-5) * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs_u - 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        perm = torch.randperm(n_data, device=device)
        tot, steps = 0.0, 0
        for i in range(0, n_data, 128):
            idx = perm[i : i + 128]
            x0 = augment_batch(x_s[idx])
            y = y_s[idx].clone()
            y[torch.rand(x0.shape[0], device=device) < 0.15] = 2
            t = torch.randint(0, T_STEPS, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            xt = sqrt_ac[t] * x0 + sqrt_om_ac[t] * noise
            loss = F.mse_loss(model(xt, t, y), noise)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
                for be, b in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(b)
            tot += loss.item(); steps += 1
        if ep % 30 == 0 or ep == 1 or ep == epochs_u:
            print(f"[v17-UNet-8x8Attn-QAT] Epoch {ep:3d}/{epochs_u} | mse={tot/steps:.4f} | lr={lr:.5f}", flush=True)

    # Recalibrate U-Net EMA BN
    ema_model.set_qat(False)
    ema_model.train()
    for m in ema_model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats(); m.momentum = None
    with torch.no_grad():
        for _ in range(200):
            idx = torch.randint(0, n_data, (64,), device=device)
            x0 = augment_batch(x_s[idx])
            y = y_s[idx].clone(); y[torch.rand(64, device=device) < 0.15] = 2
            t = torch.randint(0, T_STEPS, (64,), device=device)
            _ = ema_model(sqrt_ac[t] * x0 + sqrt_om_ac[t] * torch.randn_like(x0), t, y)
    ema_model.eval()
    torch.save({"model": ema_model.state_dict(), "alphas_cumprod": alphas_cumprod_np, "channels": CHANNELS, "residual": True, "use_bot_attn": True, "use_dec3_attn": True, "attn_dim": ATTN_DIM}, "out/persian_unet386_v17.pt")

    # 2. Fine-tune 64ch SRNet64 from v15 with exact STE INT8 + Q4.11 QAT (60 epochs)
    sr = SRNet64(c=64).to(device)
    sr_ckpt = torch.load("out/sr64_v15_64ch.pt", map_location="cpu", weights_only=False)
    sr.load_state_dict(sr_ckpt["model"])
    ema_sr = copy.deepcopy(sr).to(device)
    perc_loss = ResNetPerceptualLoss(device)

    afhq64 = np.load("data/afhq_cats_64.npy")
    p64 = np.load("data/persian_faces_64.npy")
    y64_all = (torch.from_numpy(np.concatenate([afhq64] + [p64] * 12, axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    n64 = y64_all.shape[0]
    opt_sr = torch.optim.AdamW(sr.parameters(), lr=2.0e-4, weight_decay=1e-4)
    epochs_sr = 60
    last_l1 = 0.0
    for ep in range(1, epochs_sr + 1):
        lr = 1.0e-5 + 0.5 * (2.0e-4 - 1.0e-5) * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs_sr - 1)))
        for pg in opt_sr.param_groups:
            pg["lr"] = lr
        sr.train()
        perm = torch.randperm(n64, device=device)
        tot_l1, tot_p, steps = 0.0, 0.0, 0
        for i in range(0, n64, 64):
            idx = perm[i : i + 64]
            y64 = y64_all[idx]
            flip = torch.rand((y64.shape[0], 1, 1, 1), device=device) < 0.5
            y64 = torch.where(flip, torch.flip(y64, dims=[3]), y64)
            x32 = make_degraded_32(y64)
            # Manual Q4.11 + INT8 STE forward on sr
            x64_up = fake_quant_q411(F.interpolate(x32, scale_factor=2, mode="nearest"))
            h = x64_up
            for blk in [sr.sr0, sr.sr1, sr.sr2, sr.sr3]:
                h_c = blk.bn(F.conv2d(h, fake_quant_int8_pc(blk.conv.weight), blk.conv.bias, padding=1))
                if blk.residual:
                    h_c = h_c + h
                h = fake_quant_q411(F.relu6(h_c))
            delta = F.conv2d(h, fake_quant_int8_pc(sr.sr4.weight), sr.sr4.bias, padding=1)
            pred64 = (x64_up + delta).clamp(-1.0, 1.0)
            l1 = F.l1_loss(pred64, y64)
            pl = perc_loss(pred64, y64)
            loss = l1 + 0.15 * pl
            opt_sr.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(sr.parameters(), 1.0)
            opt_sr.step()
            with torch.no_grad():
                for pe, p in zip(ema_sr.parameters(), sr.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
                for be, b in zip(ema_sr.buffers(), sr.buffers()):
                    be.copy_(b)
            tot_l1 += l1.item(); tot_p += pl.item(); steps += 1
        last_l1 = tot_l1 / steps
        if ep % 15 == 0 or ep == 1 or ep == epochs_sr:
            print(f"[v17-SR64-Q411-QAT] Epoch {ep:2d}/{epochs_sr} | l1={last_l1:.4f} | perc={tot_p/steps:.4f} | lr={lr:.5f}", flush=True)

    ema_sr.train()
    for m in ema_sr.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats(); m.momentum = None
    with torch.no_grad():
        for _ in range(150):
            idx = torch.randint(0, n64, (64,), device=device)
            _ = ema_sr(make_degraded_32(y64_all[idx]))
    ema_sr.eval()
    torch.save({"model": ema_sr.state_dict(), "channels": 64}, "out/sr64_v17_64ch.pt")

    # 3. Generate v17 64x64 preview & evaluate
    imgs32 = ddim_sample(ema_model, 16, alphas_cumprod_np, device, steps=50, cfg_scale=2.5, target_class=1)
    x32_t = (torch.from_numpy(imgs32).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    with torch.no_grad():
        x64_t = ema_sr(x32_t)
    imgs64 = ((x64_t.clamp(-1, 1) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
    save_grid_64(imgs64, "out/v17_pytorch.png", cols=4, scale=2)

    bb = models.resnet18(weights=models.ResNet18_Weights.DEFAULT); bb.fc = nn.Identity(); bb = bb.to(device).eval()
    r64 = np.load("data/persian_faces_64.npy")
    rf = get_features([Image.fromarray(a) for a in r64], bb, device)
    rmu, rcov = rf.mean(axis=0), np.cov(rf, rowvar=False)
    rc = (rf / (np.linalg.norm(rf, axis=1, keepdims=True) + 1e-8)).mean(axis=0); rc /= (np.linalg.norm(rc) + 1e-8)
    fid, sim = eval_grid("out/v17_pytorch.png", rf, rmu, rcov, rc, bb, device, native_64=True)
    print(f"v17 PyTorch 64x64: fid={fid} sim={sim}%", flush=True)

    # 4. Export PERSIAN.BIN + models/persian_v17.bin (flags=31) & update metrics.json
    bin_kb, _ = export_v17_bin(ema_model, ema_sr, alphas_cumprod_np, out_path="PERSIAN.BIN", ddim_steps=50, cfg_scale=2.5)
    shutil.copyfile("PERSIAN.BIN", "models/persian_v17.bin")
    ram_kb = int(round(bin_kb + 1334))  # +32 KB static scratch for 8x8 attn
    n_params = sum(p.numel() for p in ema_model.parameters()) + sum(p.numel() for p in ema_sr.parameters())
    with open("metrics.json", "r") as f:
        m = json.load(f)
    m["iterations"] = [it for it in m["iterations"] if it["id"] != "v17"]
    m["iterations"].append({
        "id": "v17",
        "title": "8MB Max-Memory + 8x8 & 4x4 Self-Attention + INT8/Q4.11 QAT (flags=31)",
        "date": "2026-12-05",
        "resolution": 64,
        "params": n_params,
        "bin_kb": bin_kb,
        "ram_kb": ram_kb,
        "epochs": 710,
        "final_loss": round(last_l1, 4),
        "notes": f"Full-stack 386 flagship (flags=31, {bin_kb} KB PERSIAN.BIN, ~{ram_kb} KB RAM inside 8 MB). Added 8x8 pure-integer self-attention after dec3_b (64 tokens, 224<->64, +57 KB) alongside 4x4 bottleneck self-attention, and fine-tuned both the 5.35M U-Net and 64ch 64x64 SR refiner with exact STE per-channel INT8 weight + Q4.11 activation QAT (50-step DDIM, cfg=2.50).",
        "pytorch_img": "out/v17_pytorch.png",
        "c_int8_img": "out/v17_c_int8.png",
        "persian_fid": fid,
        "persian_sim": sim,
    })
    with open("metrics.json", "w") as f:
        json.dump(m, f, indent=2); f.write("\n")
    print(f"DONE v17! params={n_params:,} bin_kb={bin_kb} ram_kb={ram_kb} pt_fid={fid} pt_sim={sim}%", flush=True)


if __name__ == "__main__":
    main()
