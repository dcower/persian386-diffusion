"""
PERSIAN386 v20 — Native 64x64 Space-to-Depth Rectified Flow ADM-U-Net (`PERSIAN.BIN v3`, version=3)
100% bit-aligned with persian_v3.h:
  - Native 64x64 via PixelUnshuffle 2x2 (64x64x3 -> 32x32x12), ZERO 32x32 SR blur bottleneck!
  - Rectified Flow (x_t = (1-t)*x0 + t*eps, v = eps - x0) + Logit-Normal sampling + SD3 s=2.0 shift
    + Input Perturbation (0.04) + Offset Noise (0.04) + 2nd-Order Heun ODE + Guidance Interval [0.15, 0.85]
  - Modern ADM Blocks: GroupNorm(G=16) + SiLU + AdaGN(scale, shift) + unclamped residual highway
    + 4-Head MHSA (4x32=128) @ 8x8 & 4x4 + pure-integer Bilinear 2x upsample
  - Mixed NF4-blk36 (4.22 bpp on deep 3x3 convs) + INT16 boundary (in_conv, out_conv) + INT8 (enc1/dec1/MHSA/AdaGN)
    + Q8.24 scales + Q4.11 activations -> ~9.6M params packed into ~5.6 MB (< 6.8 MB total RAM on 386!)
  - Trained on @data-eng's purified, canonically eye-nose aligned `data_v2/`!
"""
import copy
import json
import math
import os
import shutil
import struct
import sys
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC = b"PCAT386\x00"
Q11_ONE = 2048.0

# Exact QLoRA NF4 codebook matching V3_NF4_Q12 in persian_v3.h
NF4_Q12_NP = np.array(
    [-4096, -2852, -2151, -1617, -1165, -757, -373, 0,
     326, 659, 1008, 1384, 1805, 2305, 2961, 4096],
    dtype=np.float32,
)
NF4_FLOAT_NP = NF4_Q12_NP / 4096.0


def sinusoidal_t_emb(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """t in [0, 1] -> sinusoidal embedding scaled by 1000.0 (stored as int16 Q4.11 in PERSIAN.BIN v3)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = (t.float() * 1000.0).unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def fake_quant_nf4_blk36(w: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """STE simulation of NF4-blk36 (4 in_c x 3x3 = 36 weights per block) with uint8 block scales."""
    oc, ic, kh, kw = w.shape
    n_blk = ic // 4
    wb = w.view(oc, n_blk, 36)
    ch_max = wb.detach().abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
    blk_max = wb.detach().abs().amax(dim=2, keepdim=True)
    # uint8 block scale in [0..255]
    bs_u8 = torch.clamp(torch.round(255.0 * blk_max / ch_max), 0.0, 255.0)
    eff_scale = (ch_max * (bs_u8 / 255.0)).clamp(min=1e-7)
    norm_w = (wb / eff_scale).clamp(-1.0, 1.0)
    # Nearest codebook lookup
    idx = (norm_w.unsqueeze(-1) - codebook).abs().argmin(dim=-1)
    q_wb = codebook[idx] * eff_scale
    q_w = q_wb.view(oc, ic, kh, kw)
    return w + (q_w - w).detach()


def fake_quant_int8_pc(w: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(1, w.ndim))
    w_max = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-6)
    scale = w_max / 127.0
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (w_q - w).detach()


class QConv2dV3(nn.Conv2d):
    def __init__(self, in_c, out_c, k, padding=0, quant_fmt=0):
        super().__init__(in_c, out_c, k, padding=padding, bias=True)
        self.quant_fmt = quant_fmt  # 0=INT8, 1=INT16, 2=NF4-blk36
        self.qat = False

    def forward(self, x, codebook=None):
        if self.qat and self.quant_fmt == 2 and codebook is not None:
            w = fake_quant_nf4_blk36(self.weight, codebook)
            return F.conv2d(x, w, self.bias, padding=self.padding)
        elif self.qat and self.quant_fmt == 0:
            w = fake_quant_int8_pc(self.weight)
            return F.conv2d(x, w, self.bias, padding=self.padding)
        return F.conv2d(x, self.weight, self.bias, padding=self.padding)


class ADMResBlockV3(nn.Module):
    def __init__(self, in_c, out_c, gn_groups=16, t_dim=128, use_nf4=False):
        super().__init__()
        self.gn1 = nn.GroupNorm(gn_groups, in_c, eps=1e-5)
        fmt1 = 2 if (use_nf4 and in_c % 4 == 0) else 0
        fmt2 = 2 if (use_nf4 and out_c % 4 == 0) else 0
        self.conv1 = QConv2dV3(in_c, out_c, 3, padding=1, quant_fmt=fmt1)
        self.gn2 = nn.GroupNorm(gn_groups, out_c, eps=1e-5)
        self.ada_proj = QConv2dV3(t_dim, 2 * out_c, 1, padding=0, quant_fmt=0)
        self.conv2 = QConv2dV3(out_c, out_c, 3, padding=1, quant_fmt=fmt2)
        self.skip_conv = QConv2dV3(in_c, out_c, 1, padding=0, quant_fmt=0) if in_c != out_c else None
        # Zero-init ada_proj and conv2 for rock-solid deep ADM convergence
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, t_silu, codebook=None):
        skip = self.skip_conv(x, codebook) if self.skip_conv is not None else x
        h = self.conv1(F.silu(self.gn1(x)), codebook)
        h = self.gn2(h)
        ada = self.ada_proj(t_silu.unsqueeze(-1).unsqueeze(-1), codebook)
        scale, shift = ada.chunk(2, dim=1)
        h = F.silu((1.0 + scale) * h + shift)
        h = self.conv2(h, codebook)
        return skip + h


class MHSAV3(nn.Module):
    """4-Head MHSA (d_attn=128, 4x32) matching v3_mhsa_inplace in persian_v3.h."""
    def __init__(self, c, gn_groups=16):
        super().__init__()
        self.pre_gn = nn.GroupNorm(gn_groups, c, eps=1e-5)
        self.qkv_proj = QConv2dV3(c, 384, 1, padding=0, quant_fmt=0)
        self.o_proj = QConv2dV3(128, c, 1, padding=0, quant_fmt=0)
        nn.init.zeros_(self.o_proj.weight)
        nn.init.zeros_(self.o_proj.bias)

    def forward(self, x, codebook=None):
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv_proj(self.pre_gn(x), codebook).view(b, 3, 4, 32, n)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, 4, 32, N)
        # (B, 4, N, 32) @ (B, 4, 32, N) -> (B, 4, N, N)
        scores = torch.matmul(q.transpose(-2, -1), k) * (1.0 / math.sqrt(32.0))
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(v, attn.transpose(-2, -1)).reshape(b, 128, h, w)
        return x + self.o_proj(ctx, codebook)


class ADMUNetV3(nn.Module):
    """Native 64x64 Space-to-Depth (32x32x12) ADM-U-Net matching ModelV3 in persian_v3.h."""
    def __init__(
        self,
        in_ch=12,
        channels=(64, 128, 192, 320),
        num_res=2,
        gn_groups=16,
        attn_mask=0b1100,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.channels = tuple(channels)
        self.num_res = num_res
        self.gn_groups = gn_groups
        self.attn_mask = attn_mask
        self.register_buffer("nf4_codebook", torch.from_numpy(NF4_FLOAT_NP))

        self.t_fc1 = QConv2dV3(64, 128, 1, padding=0, quant_fmt=0)
        self.t_fc2 = QConv2dV3(128, 128, 1, padding=0, quant_fmt=0)
        self.class_emb = nn.Embedding(3, 128)  # 0=general_cat, 1=persian, 2=uncond

        # INT16 boundary input conv
        self.in_conv = QConv2dV3(in_ch, channels[0], 3, padding=1, quant_fmt=1)

        # Encoder levels 0..2
        self.enc_res = nn.ModuleList()
        self.enc_attn = nn.ModuleList()
        for lvl in range(3):
            blocks = nn.ModuleList()
            use_nf4 = (lvl >= 1)  # keep level-0 (64ch) INT8, deep levels NF4-blk36!
            for r in range(num_res):
                ic = channels[lvl - 1] if (r == 0 and lvl > 0) else channels[lvl]
                blocks.append(ADMResBlockV3(ic, channels[lvl], gn_groups, 128, use_nf4=use_nf4))
            self.enc_res.append(blocks)
            self.enc_attn.append(MHSAV3(channels[lvl], gn_groups) if (attn_mask & (1 << lvl)) else nn.Identity())

        # Bottleneck level 3 (4x4)
        self.bot_res0 = ADMResBlockV3(channels[2], channels[3], gn_groups, 128, use_nf4=True)
        self.bot_attn = MHSAV3(channels[3], gn_groups) if (attn_mask & (1 << 3)) else nn.Identity()
        self.bot_res1 = ADMResBlockV3(channels[3], channels[3], gn_groups, 128, use_nf4=True)

        # Decoder levels 2..0
        self.dec_res = nn.ModuleList()
        self.dec_attn = nn.ModuleList()
        for lvl in range(3):
            blocks = nn.ModuleList()
            use_nf4 = (lvl >= 1)
            for r in range(num_res):
                ic = (channels[lvl + 1] + channels[lvl]) if r == 0 else channels[lvl]
                blocks.append(ADMResBlockV3(ic, channels[lvl], gn_groups, 128, use_nf4=use_nf4))
            self.dec_res.append(blocks)
            self.dec_attn.append(MHSAV3(channels[lvl], gn_groups) if (attn_mask & (1 << lvl)) else nn.Identity())

        self.out_gn = nn.GroupNorm(gn_groups, channels[0], eps=1e-5)
        # INT16 boundary output conv
        self.out_conv = QConv2dV3(channels[0], in_ch, 3, padding=1, quant_fmt=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def set_qat(self, enabled: bool):
        for m in self.modules():
            if isinstance(m, QConv2dV3):
                m.qat = enabled

    def forward(self, x, t, y):
        cb = self.nf4_codebook
        t_sin = sinusoidal_t_emb(t, 64).unsqueeze(-1).unsqueeze(-1)
        th = F.silu(self.t_fc1(t_sin, cb))
        t_emb = self.t_fc2(th, cb).squeeze(-1).squeeze(-1) + self.class_emb(y)
        t_silu = F.silu(t_emb)

        h = self.in_conv(x, cb)
        skips = []
        for lvl in range(3):
            for rb in self.enc_res[lvl]:
                h = rb(h, t_silu, cb)
            if not isinstance(self.enc_attn[lvl], nn.Identity):
                h = self.enc_attn[lvl](h, cb)
            skips.append(h)
            h = F.avg_pool2d(h, 2)

        h = self.bot_res0(h, t_silu, cb)
        if not isinstance(self.bot_attn, nn.Identity):
            h = self.bot_attn(h, cb)
        h = self.bot_res1(h, t_silu, cb)

        for lvl in range(2, -1, -1):
            h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
            h = torch.cat([h, skips[lvl]], dim=1)
            for rb in self.dec_res[lvl]:
                h = rb(h, t_silu, cb)
            if not isinstance(self.dec_attn[lvl], nn.Identity):
                h = self.dec_attn[lvl](h, cb)

        h = F.silu(self.out_gn(h))
        return self.out_conv(h, cb)


def make_shifted_rf_schedule(steps: int, shift: float = 2.0) -> np.ndarray:
    """SD3 resolution-shifted Rectified Flow schedule t in [1 -> 0]: t' = s*t / (1 + (s-1)*t)."""
    u = np.linspace(1.0, 0.0, steps + 1, dtype=np.float64)
    t = (shift * u) / (1.0 + (shift - 1.0) * u)
    t[0] = 1.0
    t[-1] = 0.0
    return t


@torch.no_grad()
def sample_rf_v3(
    model,
    n_samples: int,
    device: torch.device,
    steps: int = 25,
    shift: float = 2.0,
    cfg_scale: float = 2.5,
    cfg_tmin: float = 0.15,
    cfg_tmax: float = 0.85,
    solver: str = "heun",
    seed: int = 42,
):
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n_samples, model.in_ch, 32, 32), generator=g, device=device)
    y_c = torch.ones((n_samples,), device=device, dtype=torch.long)
    y_u = torch.full((n_samples,), 2, device=device, dtype=torch.long)
    ts = make_shifted_rf_schedule(steps, shift=shift)

    def eval_v(x_cur, t_val):
        t_t = torch.full((n_samples,), float(t_val), device=device, dtype=torch.float32)
        if cfg_scale > 1.0 and cfg_tmin <= t_val <= cfg_tmax:
            vu = model(x_cur, t_t, y_u)
            vc = model(x_cur, t_t, y_c)
            return vu + cfg_scale * (vc - vu)
        return model(x_cur, t_t, y_c)

    v_prev = None
    for s in range(steps):
        t_cur = float(ts[s])
        t_next = float(ts[s + 1])
        dt = t_cur - t_next
        if solver == "heun" and s < steps - 1:
            v1 = eval_v(x, t_cur)
            x_pred = x - dt * v1
            v2 = eval_v(x_pred, t_next)
            x = x - 0.5 * dt * (v1 + v2)
        elif solver == "ab2":
            v1 = eval_v(x, t_cur)
            v_eff = v1 if v_prev is None else (1.5 * v1 - 0.5 * v_prev)
            v_prev = v1
            x = x - dt * v_eff
        else:
            v1 = eval_v(x, t_cur)
            x = x - dt * v1

    if model.in_ch == 12:
        img = F.pixel_shuffle(x, 2)  # (N, 3, 64, 64)
    else:
        img = x
    imgs = ((img.clamp(-1.0, 1.0) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
    return imgs


# ---- Exact PERSIAN.BIN v3 Serializer (matches persian_v3.h byte-for-byte!) ----
def write_gn_v3(f, gn: nn.GroupNorm):
    gamma = np.clip(np.round(gn.weight.detach().float().cpu().numpy() * Q11_ONE), -32768, 32767).astype("<i2")
    beta = np.clip(np.round(gn.bias.detach().float().cpu().numpy() * Q11_ONE), -32768, 32767).astype("<i2")
    f.write(gamma.tobytes())
    f.write(beta.tobytes())


def write_conv_v3(f, conv: QConv2dV3):
    w = conv.weight.detach().float().cpu().numpy()
    b = conv.bias.detach().float().cpu().numpy()
    out_c, in_c, kh, kw = w.shape
    fmt = conv.quant_fmt
    f.write(struct.pack("<IIII", in_c, out_c, kh, fmt))

    if fmt == 0:  # INT8 + Q8.24 scale
        scale_q24 = np.zeros((out_c,), dtype="<i4")
        w_q = np.zeros_like(w, dtype=np.int8)
        for oc in range(out_c):
            w_max = max(float(np.max(np.abs(w[oc]))), 1e-8)
            w_q[oc] = np.clip(np.round(w[oc] * (127.0 / w_max)), -127, 127).astype(np.int8)
            scale_q24[oc] = int(round((w_max / 127.0) * (1 << 24)))
        f.write(scale_q24.tobytes())
        f.write(w_q.tobytes())
    elif fmt == 1:  # INT16 + Q8.24 scale
        scale_q24 = np.zeros((out_c,), dtype="<i4")
        w_q = np.zeros_like(w, dtype="<i2")
        for oc in range(out_c):
            w_max = max(float(np.max(np.abs(w[oc]))), 1e-8)
            w_q[oc] = np.clip(np.round(w[oc] * (32767.0 / w_max)), -32767, 32767).astype("<i2")
            scale_q24[oc] = int(round((w_max / 32767.0) * (1 << 24)))
        f.write(scale_q24.tobytes())
        f.write(w_q.tobytes())
    elif fmt == 2:  # NF4-blk36 (exact match to persian_v3.h:447-462!)
        assert kh == 3 and kw == 3 and (in_c % 4 == 0)
        n_blk = in_c // 4
        scale_q24 = np.zeros((out_c,), dtype="<i4")
        blk_scale = np.zeros((out_c, n_blk), dtype=np.uint8)
        nibbles = np.zeros((out_c, n_blk, 18), dtype=np.uint8)
        for oc in range(out_c):
            wb = w[oc].reshape(n_blk, 36)
            ch_max = max(float(np.max(np.abs(wb))), 1e-8)
            # In C: w_tmp = round(NF4_Q12[nib] * bs / 256), then final val = (acc * scale_q24) >> 28.
            # Effective w = (NF4_Q12/4096) * (bs/255) * ch_max
            #             = ((NF4_Q12 * bs) / 256) * (ch_max / (255 * 16))
            #             = w_tmp * (scale_q24 / 2^28)  => scale_q24 = round((ch_max / 255.0) * 2^24) !
            scale_q24[oc] = int(round((ch_max / 255.0) * (1 << 24)))
            for bi in range(n_blk):
                bmax = float(np.max(np.abs(wb[bi])))
                bs = int(np.clip(round(255.0 * bmax / ch_max), 0, 255))
                blk_scale[oc, bi] = bs
                if bs == 0:
                    idxs = np.full((36,), 7, dtype=np.uint8)  # codebook[7] == 0
                else:
                    eff = ch_max * (bs / 255.0)
                    nw = np.clip(wb[bi] / eff, -1.0, 1.0)
                    idxs = np.argmin(np.abs(nw[:, None] - NF4_FLOAT_NP[None, :]), axis=1).astype(np.uint8)
                nibbles[oc, bi] = (idxs[0::2] & 0x0F) | ((idxs[1::2] & 0x0F) << 4)
        f.write(scale_q24.tobytes())
        f.write(blk_scale.tobytes())
        f.write(nibbles.tobytes())
    else:
        raise ValueError(f"Unknown fmt {fmt}")

    bias_q11 = np.round(b * Q11_ONE).astype("<i4")
    f.write(bias_q11.tobytes())


def write_resblock_v3(f, rb: ADMResBlockV3):
    write_gn_v3(f, rb.gn1)
    write_conv_v3(f, rb.conv1)
    write_gn_v3(f, rb.gn2)
    write_conv_v3(f, rb.ada_proj)
    write_conv_v3(f, rb.conv2)
    if rb.skip_conv is not None:
        write_conv_v3(f, rb.skip_conv)


def write_mhsa_v3(f, mh: MHSAV3):
    write_gn_v3(f, mh.pre_gn)
    write_conv_v3(f, mh.qkv_proj)
    write_conv_v3(f, mh.o_proj)


def export_v3_bin(
    model: ADMUNetV3,
    out_path: str,
    rf_steps: int = 25,
    shift: float = 2.0,
    solver: int = 2,
    cfg_scale: float = 2.5,
    cfg_tmin: float = 0.15,
    cfg_tmax: float = 0.85,
    esr128=None,
):
    model.eval().cpu()
    flags_v3 = 1 if esr128 is not None else 0
    ts = make_shifted_rf_schedule(rf_steps, shift=shift)
    t_q16 = np.clip(np.round(ts * 65536.0), 0, 65536).astype("<u4")
    t_sin = sinusoidal_t_emb(torch.from_numpy(ts.astype(np.float32)), 64).numpy()
    t_sin_q11 = np.clip(np.round(t_sin * Q11_ONE), -32768, 32767).astype("<i2")

    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(
            struct.pack(
                "<16I",
                3,  # version=3
                rf_steps,
                solver,
                model.in_ch,
                model.channels[0],
                model.channels[1],
                model.channels[2],
                model.channels[3],
                model.num_res,
                model.gn_groups,
                model.attn_mask,
                int(round(cfg_scale * 256.0)),
                int(round(cfg_tmin * 65536.0)),
                int(round(cfg_tmax * 65536.0)),
                flags_v3,
                0,  # reserved
            )
        )
        f.write(t_q16.tobytes())
        f.write(t_sin_q11.tobytes())
        write_conv_v3(f, model.t_fc1)
        write_conv_v3(f, model.t_fc2)
        cemb_q11 = np.clip(np.round(model.class_emb.weight.detach().float().cpu().numpy() * Q11_ONE), -32768, 32767).astype("<i2")
        f.write(cemb_q11.tobytes())

        write_conv_v3(f, model.in_conv)
        for lvl in range(3):
            for rb in model.enc_res[lvl]:
                write_resblock_v3(f, rb)
            if model.attn_mask & (1 << lvl):
                write_mhsa_v3(f, model.enc_attn[lvl])

        write_resblock_v3(f, model.bot_res0)
        if model.attn_mask & (1 << 3):
            write_mhsa_v3(f, model.bot_attn)
        write_resblock_v3(f, model.bot_res1)

        for lvl in range(2, -1, -1):
            for rb in model.dec_res[lvl]:
                write_resblock_v3(f, rb)
            if model.attn_mask & (1 << lvl):
                write_mhsa_v3(f, model.dec_attn[lvl])

        write_gn_v3(f, model.out_gn)
        write_conv_v3(f, model.out_conv)

        if esr128 is not None:
            for blk in esr128:
                write_conv_v3(f, blk)

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Wrote {out_path} (v3, steps={rf_steps}, solver={solver}, cfg={cfg_scale:.2f}, flags_v3={flags_v3}): {size_kb:.1f} KB", flush=True)
    return round(size_kb, 1)


def save_grid_64(imgs64, path, cols=4, scale=2):
    n = len(imgs64)
    rows = (n + cols - 1) // cols
    grid = Image.new("RGB", (cols * 64, rows * 64))
    for i, im in enumerate(imgs64):
        r, c = divmod(i, cols)
        grid.paste(Image.fromarray(im), (c * 64, r * 64))
    if scale != 1:
        grid = grid.resize((cols * 64 * scale, rows * 64 * scale), Image.Resampling.NEAREST)
    grid.save(path)


def augment_64_canonical(x64: torch.Tensor) -> torch.Tensor:
    """Canonical eye-nose aligned augmentation: hflip + mild color jitter ONLY (NO translation jitter!)."""
    b = x64.shape[0]
    flip = torch.rand((b, 1, 1, 1), device=x64.device) < 0.5
    x = torch.where(flip, torch.flip(x64, dims=[3]), x64)
    scale = 1.0 + (torch.rand((b, 1, 1, 1), device=x.device) * 0.08 - 0.04)
    shift = torch.rand((b, 1, 1, 1), device=x.device) * 0.06 - 0.03
    return (x * scale + shift).clamp(-1.0, 1.0)


def train_rf_stage(
    name,
    model,
    ema_model,
    x64_all,
    y_all,
    device,
    epochs,
    warmup_epochs,
    base_lr,
    min_lr,
    batch_size=64,
    grad_accum=2,
    ema_warmup=True,
    log_every=10,
    sample_prefix=None,
    sample_every=50,
    shift=2.0,
):
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    n_data = x64_all.shape[0]
    global_step = 0
    last_loss = 0.0

    for ep in range(1, epochs + 1):
        if ep <= warmup_epochs:
            lr = base_lr * (ep / max(1, warmup_epochs))
        else:
            p = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * p))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        perm = torch.randperm(n_data, device=device)
        tot_loss, steps = 0.0, 0
        opt.zero_grad()

        for step_idx, i in enumerate(range(0, n_data, batch_size)):
            idx = perm[i : i + batch_size]
            x0_img = augment_64_canonical(x64_all[idx])
            # Space-to-Depth: (B, 3, 64, 64) -> (B, 12, 32, 32)
            x0 = F.pixel_unshuffle(x0_img, 2)
            y = y_all[idx].clone()
            y[torch.rand(x0.shape[0], device=device) < 0.15] = 2  # 15% CFG dropout

            # SD3 Logit-Normal + shift=2.0 timestep sampling in (0.001, 0.999)
            u = torch.sigmoid(torch.randn((x0.shape[0],), device=device))
            t = (shift * u) / (1.0 + (shift - 1.0) * u)
            t = t.clamp(0.001, 0.999)
            t_view = t.view(-1, 1, 1, 1)

            # Standard noise + 0.04 Offset Noise (unlocks deep black/white coats!)
            eps = torch.randn_like(x0) + 0.04 * torch.randn((x0.shape[0], x0.shape[1], 1, 1), device=device)
            # Input Perturbation (0.04) on x_t only (cures train-inference INT8 drift!)
            x_t = (1.0 - t_view) * x0 + t_view * (eps + 0.04 * torch.randn_like(x0))
            v_target = eps - x0

            v_pred = model(x_t, t, y)
            loss = F.mse_loss(v_pred, v_target)
            (loss / grad_accum).backward()

            if (step_idx + 1) % grad_accum == 0 or (i + batch_size) >= n_data:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                global_step += 1
                decay = min(0.997, (1.0 + global_step) / (10.0 + global_step)) if ema_warmup else 0.996
                with torch.no_grad():
                    for pe, p in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(decay).add_(p, alpha=1.0 - decay)

            tot_loss += loss.item()
            steps += 1

        last_loss = tot_loss / max(1, steps)
        if ep % log_every == 0 or ep == 1 or ep == epochs:
            print(f"[{name}] Ep {ep:3d}/{epochs} | rf_mse={last_loss:.4f} | lr={lr:.5f}", flush=True)
        if sample_prefix and (ep % sample_every == 0 or ep == epochs):
            imgs = sample_rf_v3(ema_model, 16, device, steps=25, shift=shift, cfg_scale=2.5, solver="heun", seed=42)
            save_grid_64(imgs, f"out/{sample_prefix}_ep{ep:03d}.png", cols=4, scale=2)
    return last_loss


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    channels = (64, 128, 192, 320)  # ~9.3M params -> ~5.3 MB in NF4-blk36 (< 6.6 MB total 386 RAM!)
    print(f"Training v20 Native 64x64 Space-to-Depth Rectified Flow ADM-U-Net on: {device}", flush=True)

    # Load canonically aligned data_v2/
    p_arr = np.load("data_v2/persian_aligned_64.npy")
    c_arr = np.load("data_v2/cats_aligned_64.npy")
    print(f"Loaded data_v2: persian_aligned_64={p_arr.shape}, cats_aligned_64={c_arr.shape}", flush=True)

    model = ADMUNetV3(in_ch=12, channels=channels, num_res=2, gn_groups=16, attn_mask=0b1100).to(device)
    ema_model = copy.deepcopy(model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ADMUNetV3 params: {n_params:,} (channels={channels}, num_res=2, attn=8x8+4x4)", flush=True)
    os.makedirs("out", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # ---- Stage 1: Joint Aligned Cats + 4x Upsampled Pure Persians ----
    rng = np.random.default_rng(2020)
    # Use all 15,472 aligned cats + 4x 1,202 pure aligned Persians = 20,280 canonical faces!
    c_sub = c_arr
    p_up = np.concatenate([p_arr] * 4, axis=0)
    x_s1 = (torch.from_numpy(np.concatenate([c_sub, p_up], axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    y_s1 = torch.from_numpy(np.concatenate([np.zeros(len(c_sub), dtype=np.int64), np.ones(len(p_up), dtype=np.int64)])).long().to(device)
    print(f"Stage 1 dataset: {x_s1.shape} (cats={len(c_sub)}, persian_up={len(p_up)})", flush=True)

    train_rf_stage(
        name="v20-Stage1-RF64",
        model=model,
        ema_model=ema_model,
        x64_all=x_s1,
        y_all=y_s1,
        device=device,
        epochs=80,
        warmup_epochs=5,
        base_lr=4.0e-4,
        min_lr=8.0e-5,
        batch_size=64,
        grad_accum=2,
        ema_warmup=True,
        log_every=10,
        sample_prefix="v20_s1",
        sample_every=40,
        shift=2.0,
    )

    model.load_state_dict(ema_model.state_dict())
    torch.save({"model": ema_model.state_dict(), "channels": channels}, "out/v20_stage1.pt")

    # ---- Stage 2: Pure Persian Polish + NF4-blk36 & INT8 STE QAT ----
    c_mix = c_arr[rng.choice(len(c_arr), size=min(1200, len(c_arr)), replace=False)]
    p_s2 = np.concatenate([p_arr] * 4, axis=0)  # 4,808 pure aligned Persians (80% Persian, 20% cat)
    x_s2 = (torch.from_numpy(np.concatenate([c_mix, p_s2], axis=0)).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    y_s2 = torch.from_numpy(np.concatenate([np.zeros(len(c_mix), dtype=np.int64), np.ones(len(p_s2), dtype=np.int64)])).long().to(device)
    print(f"Stage 2 Pure-Persian + NF4 QAT dataset: {x_s2.shape}", flush=True)

    model.set_qat(True)
    last_loss = train_rf_stage(
        name="v20-Stage2-PersianNF4QAT",
        model=model,
        ema_model=ema_model,
        x64_all=x_s2,
        y_all=y_s2,
        device=device,
        epochs=60,
        warmup_epochs=4,
        base_lr=1.2e-4,
        min_lr=1.0e-5,
        batch_size=64,
        grad_accum=2,
        ema_warmup=False,
        log_every=10,
        sample_prefix="v20_s2",
        sample_every=30,
        shift=2.0,
    )
    model.set_qat(False)

    torch.save({"model": ema_model.state_dict(), "channels": channels, "num_res": 2, "gn_groups": 16, "attn_mask": 0b1100}, "out/persian_v20.pt")

    # Generate 16-sample and 64-sample grids across CFG scales (25-step Heun)
    for w in [1.8, 2.2, 2.5, 3.0]:
        imgs16 = sample_rf_v3(ema_model, 16, device, steps=25, shift=2.0, cfg_scale=w, solver="heun", seed=42)
        save_grid_64(imgs16, f"out/v20_cfg_{str(w).replace('.', '_')}.png", cols=4, scale=2)
    imgs64 = sample_rf_v3(ema_model, 64, device, steps=25, shift=2.0, cfg_scale=2.5, solver="heun", seed=42)
    save_grid_64(imgs64, "out/v20_pytorch_64.png", cols=8, scale=1)
    shutil.copyfile("out/v20_cfg_2_5.png", "out/v20_pytorch.png")

    bin_kb = export_v3_bin(ema_model, "models/persian_v20.bin", rf_steps=25, shift=2.0, solver=2, cfg_scale=2.5, cfg_tmin=0.15, cfg_tmax=0.85)
    ram_kb = int(round(bin_kb + 992))
    print(f"DONE v20! params={n_params:,} bin_kb={bin_kb} ram_kb={ram_kb} last_rf_mse={last_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
