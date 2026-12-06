"""
PERSIAN386 v18 — Cascaded 64x64 Conditional Diffusion Refiner (flags=59: flags & 32)
Replaces 1-step SR with a 10-step 64x64 conditional diffusion refiner (5 Conv3x3 layers,
6->48->48->48->48->3, ~90 KB INT8 weights, 0 extra static RAM!) conditioned on nearest2x(x32)
and trained with cosine schedule + STE INT8/Q4.11 QAT on 5,653 native 64x64 AFHQv2 cats +
12x 200 aligned 64x64 Oxford-IIIT Persian faces!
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

from train import T_STEPS, CHANNELS, ATTN_DIM, cosine_beta_schedule, SinusoidalTimeEmb, ddim_sample
from train_sr64 import make_degraded_32, save_grid_64
from train_v17 import TinyUNet386V17, ConvBNReLU6Q411, fake_quant_int8_pc, fake_quant_q411, fold_conv_bn, quantize_layer_q411, MAGIC, Q_ONE
from eval_metrics import get_features, eval_grid

SR_T_STEPS = 100
SR_DDIM_STEPS = 10


class CascadedSRDiff64(nn.Module):
    def __init__(self, c=48, time_dim=64):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )
        self.sr_d0 = ConvBNReLU6Q411(6, c, time_dim, residual=False)
        self.sr_d1 = ConvBNReLU6Q411(c, c, None, residual=True)
        self.sr_d2 = ConvBNReLU6Q411(c, c, time_dim, residual=True)
        self.sr_d3 = ConvBNReLU6Q411(c, c, None, residual=True)
        self.sr_d4 = nn.Conv2d(c, 3, 3, padding=1, bias=True)
        self.qat = False

    def set_qat(self, enabled: bool):
        self.qat = enabled
        for m in [self.sr_d0, self.sr_d1, self.sr_d2, self.sr_d3]:
            m.qat = enabled

    def forward(self, x64_t, cond64, t):
        t_emb = self.time_mlp(t)
        h = torch.cat([x64_t, cond64], dim=1)
        h = self.sr_d0(h, t_emb)
        h = self.sr_d1(h)
        h = self.sr_d2(h, t_emb)
        h = self.sr_d3(h)
        if self.qat:
            return F.conv2d(h, fake_quant_int8_pc(self.sr_d4.weight), self.sr_d4.bias, padding=1)
        return self.sr_d4(h)


@torch.no_grad()
def sample_cascaded_sr64(sr_diff, x32, sr_ac_np, device, steps=SR_DDIM_STEPS, seed=123):
    sr_diff.eval()
    cond64 = F.interpolate(x32, scale_factor=2, mode="nearest")
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn_like(cond64, generator=g)
    ts = np.linspace(SR_T_STEPS - 1, 0, steps, dtype=np.int64)
    for i in range(steps):
        t_cur = int(ts[i])
        t_t = torch.full((x.shape[0],), t_cur, device=device, dtype=torch.long)
        eps = sr_diff(x, cond64, t_t)
        a_t = float(sr_ac_np[t_cur])
        x0 = ((x - math.sqrt(1.0 - a_t) * eps) / math.sqrt(a_t)).clamp(-1.0, 1.0)
        if i == steps - 1:
            x = x0
        else:
            a_next = float(sr_ac_np[int(ts[i + 1])])
            x = math.sqrt(a_next) * x0 + math.sqrt(1.0 - a_next) * eps
    return x


def export_v18_bin(model, sr_diff, main_ac, sr_ac, out_path="PERSIAN.BIN", ddim_steps=50, sr_steps=SR_DDIM_STEPS, cfg_scale=2.5):
    model.eval().cpu()
    sr_diff.eval().cpu()
    cfg_scale_q8 = int(round(cfg_scale * 256.0))
    flags = 1 | 2 | 8 | 16 | 32  # 59: residual + 4x4 attn + Q4.11 + 8x8 attn + cascaded 64x64 diffusion SR!

    ts = np.linspace(T_STEPS - 1, 0, ddim_steps, dtype=np.int64)
    with torch.no_grad():
        t_tensor = torch.from_numpy(ts).long()
        t_base = model.time_mlp(t_tensor)
        t_c = t_base + model.class_emb(torch.ones_like(t_tensor))
        t_u = t_base + model.class_emb(torch.full_like(t_tensor, 2))

    sr_ts = np.linspace(SR_T_STEPS - 1, 0, sr_steps, dtype=np.int64)
    with torch.no_grad():
        sr_t_embs = sr_diff.time_mlp(torch.from_numpy(sr_ts).long())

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
            a_t = float(main_ac[int(ts[i])])
            inv_s = int(round((1.0 / math.sqrt(a_t)) * 65536.0))
            om_s = int(round(math.sqrt(1.0 - a_t) * 65536.0))
            if i == ddim_steps - 1:
                sn, omn = 65536, 0
            else:
                an = float(main_ac[int(ts[i + 1])])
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

        # Cascaded 64x64 Conditional Diffusion Refiner (flags & 32)
        f.write(struct.pack("<I", sr_steps))
        for i in range(sr_steps):
            a_t = float(sr_ac[int(sr_ts[i])])
            inv_s = int(round((1.0 / math.sqrt(a_t)) * 65536.0))
            om_s = int(round(math.sqrt(1.0 - a_t) * 65536.0))
            if i == sr_steps - 1:
                sn, omn = 65536, 0
            else:
                an = float(sr_ac[int(sr_ts[i + 1])])
                sn = int(round(math.sqrt(an) * 65536.0))
                omn = int(round(math.sqrt(1.0 - an) * 65536.0))
            f.write(struct.pack("<iiii", inv_s, om_s, sn, omn))

        for block, has_time in [(sr_diff.sr_d0, True), (sr_diff.sr_d1, False), (sr_diff.sr_d2, True), (sr_diff.sr_d3, False)]:
            w_np, b_np = fold_conv_bn(block.conv, block.bn)
            tb_np = block.time_proj(sr_t_embs).detach().numpy() if has_time else None
            w_q, sc, bq, tbc, _ = quantize_layer_q411(w_np, b_np, tb_np, None)
            oc, ic, _, _ = w_q.shape
            f.write(struct.pack("<IIII", ic, oc, 1 if has_time else 0, 1))
            f.write(sc.tobytes()); f.write(w_q.tobytes()); f.write(bq.tobytes())
            if tbc is not None:
                f.write(tbc.tobytes())
            total_weights += w_q.size

        # sr_d4 (no BN, no ReLU6, no time)
        w_q, sc, bq, _, _ = quantize_layer_q411(sr_diff.sr_d4.weight.detach().numpy(), sr_diff.sr_d4.bias.detach().numpy())
        oc, ic, _, _ = w_q.shape
        f.write(struct.pack("<IIII", ic, oc, 0, 0))
        f.write(sc.tobytes()); f.write(w_q.tobytes()); f.write(bq.tobytes())
        total_weights += w_q.size

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Wrote {out_path} (v2, flags=59, steps={ddim_steps}+{sr_steps}SR, cfg={cfg_scale:.2f}): {size_kb:.1f} KB ({total_weights:,} int8 weights)", flush=True)
    return round(size_kb, 1), total_weights


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training v18 Cascaded 64x64 Conditional Diffusion Refiner (flags=59) on: {device}", flush=True)

    betas_sr = cosine_beta_schedule(SR_T_STEPS).to(device)
    sr_ac = torch.cumprod(1.0 - betas_sr, dim=0)
    sr_ac_np = sr_ac.cpu().numpy()
    sqrt_ac = torch.sqrt(sr_ac).view(-1, 1, 1, 1)
    sqrt_om_ac = torch.sqrt(1.0 - sr_ac).view(-1, 1, 1, 1)

    afhq64 = np.load("data/afhq_cats_64.npy")
    p64 = np.load("data/persian_faces_64.npy")
    y64_all = (torch.from_numpy(np.concatenate([afhq64] + [p64] * 12, axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    n64 = y64_all.shape[0]
    print(f"v18 Cascaded SR64 dataset: {y64_all.shape}", flush=True)

    sr_diff = CascadedSRDiff64(c=48, time_dim=64).to(device)
    ema_sr = copy.deepcopy(sr_diff).to(device)
    opt = torch.optim.AdamW(sr_diff.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 120
    last_mse = 0.0
    global_step = 0

    for ep in range(1, epochs + 1):
        sr_diff.set_qat(ep > 80)
        lr = 2.0e-5 + 0.5 * (1.5e-3 - 2.0e-5) * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs - 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        sr_diff.train()
        perm = torch.randperm(n64, device=device)
        tot, steps = 0.0, 0
        for i in range(0, n64, 64):
            idx = perm[i : i + 64]
            y64 = y64_all[idx]
            flip = torch.rand((y64.shape[0], 1, 1, 1), device=device) < 0.5
            y64 = torch.where(flip, torch.flip(y64, dims=[3]), y64)
            cond64 = F.interpolate(make_degraded_32(y64), scale_factor=2, mode="nearest")
            t = torch.randint(0, SR_T_STEPS, (y64.shape[0],), device=device)
            noise = torch.randn_like(y64)
            xt = sqrt_ac[t] * y64 + sqrt_om_ac[t] * noise
            loss = F.mse_loss(sr_diff(xt, cond64, t), noise)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(sr_diff.parameters(), 1.0)
            opt.step()
            global_step += 1
            decay = min(0.996, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, p in zip(ema_sr.parameters(), sr_diff.parameters()):
                    pe.mul_(decay).add_(p, alpha=1.0 - decay)
                for be, b in zip(ema_sr.buffers(), sr_diff.buffers()):
                    be.copy_(b)
            tot += loss.item(); steps += 1
        last_mse = tot / steps
        if ep % 20 == 0 or ep == 1 or ep == epochs:
            print(f"[v18-CascadedSR64] Epoch {ep:3d}/{epochs} | mse={last_mse:.4f} | qat={ep > 80} | lr={lr:.5f}", flush=True)

    # Recalibrate BN on ema_sr
    ema_sr.set_qat(False)
    ema_sr.train()
    for m in ema_sr.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats(); m.momentum = None
    with torch.no_grad():
        for _ in range(150):
            idx = torch.randint(0, n64, (64,), device=device)
            y64 = y64_all[idx]
            cond64 = F.interpolate(make_degraded_32(y64), scale_factor=2, mode="nearest")
            t = torch.randint(0, SR_T_STEPS, (64,), device=device)
            _ = ema_sr(sqrt_ac[t] * y64 + sqrt_om_ac[t] * torch.randn_like(y64), cond64, t)
    ema_sr.eval()
    torch.save({"model": ema_sr.state_dict(), "sr_alphas_cumprod": sr_ac_np, "c": 48}, "out/sr_diff64_v18.pt")

    # Load v17 32x32 U-Net and sample 64x64 via 10-step cascaded diffusion!
    v17_ckpt = torch.load("out/persian_unet386_v17.pt", map_location="cpu", weights_only=False)
    unet = TinyUNet386V17(time_dim=64, channels=CHANNELS, residual=True, attn_dim=ATTN_DIM).to(device)
    unet.load_state_dict(v17_ckpt["model"])
    unet.eval()
    imgs32 = ddim_sample(unet, 16, v17_ckpt["alphas_cumprod"], device, steps=50, cfg_scale=2.5, target_class=1)
    x32_t = (torch.from_numpy(imgs32).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    x64_t = sample_cascaded_sr64(ema_sr, x32_t, sr_ac_np, device, steps=SR_DDIM_STEPS, seed=123)
    imgs64 = ((x64_t.clamp(-1, 1) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
    save_grid_64(imgs64, "out/v18_pytorch.png", cols=4, scale=2)

    bb = models.resnet18(weights=models.ResNet18_Weights.DEFAULT); bb.fc = nn.Identity(); bb = bb.to(device).eval()
    r64 = np.load("data/persian_faces_64.npy")
    rf = get_features([Image.fromarray(a) for a in r64], bb, device)
    rmu, rcov = rf.mean(axis=0), np.cov(rf, rowvar=False)
    rc = (rf / (np.linalg.norm(rf, axis=1, keepdims=True) + 1e-8)).mean(axis=0); rc /= (np.linalg.norm(rc) + 1e-8)
    fid, sim = eval_grid("out/v18_pytorch.png", rf, rmu, rcov, rc, bb, device, native_64=True)
    print(f"v18 PyTorch 64x64 Cascaded Diffusion: fid={fid} sim={sim}%", flush=True)

    bin_kb, _ = export_v18_bin(unet, ema_sr, v17_ckpt["alphas_cumprod"], sr_ac_np, out_path="PERSIAN.BIN", ddim_steps=50, sr_steps=SR_DDIM_STEPS, cfg_scale=2.5)
    shutil.copyfile("PERSIAN.BIN", "models/persian_v18.bin")
    ram_kb = int(round(bin_kb + 1334))
    n_params = sum(p.numel() for p in unet.parameters()) + sum(p.numel() for p in ema_sr.parameters())
    with open("metrics.json", "r") as f:
        m = json.load(f)
    m["iterations"] = [it for it in m["iterations"] if it["id"] != "v18"]
    m["iterations"].append({
        "id": "v18",
        "title": "Cascaded 64x64 Conditional Diffusion + 8x8 & 4x4 Attn + Q4.11 (flags=59)",
        "date": "2026-12-05",
        "resolution": 64,
        "params": n_params,
        "bin_kb": bin_kb,
        "ram_kb": ram_kb,
        "epochs": 830,
        "final_loss": round(last_mse, 4),
        "notes": f"True cascaded diffusion on a 386 (flags=59, {bin_kb} KB PERSIAN.BIN, ~{ram_kb} KB RAM inside 8 MB): 50-step 32x32 CFG + 4x4/8x8 self-attention U-Net followed by a 10-step 64x64 conditional diffusion refiner (48ch, ~90 KB weights, 0 extra static RAM, Q4.11 activations).",
        "pytorch_img": "out/v18_pytorch.png",
        "c_int8_img": "out/v18_c_int8.png",
        "persian_fid": fid,
        "persian_sim": sim,
    })
    with open("metrics.json", "w") as f:
        json.dump(m, f, indent=2); f.write("\n")
    print(f"DONE v18! params={n_params:,} bin_kb={bin_kb} ram_kb={ram_kb} pt_fid={fid} pt_sim={sim}%", flush=True)


if __name__ == "__main__":
    main()
