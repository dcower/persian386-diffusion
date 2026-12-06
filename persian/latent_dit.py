"""
PERSIAN386 v4 — Latent Rectified Flow DiT + f=4 GAN-VAE (`persian/latent_dit.py`).

100% bit-aligned with locked `PERSIAN.BIN v4` (`version=4`, #183/#185) and `persian_v4.h`:
  1. f=4 GAN-VAE (`64x64x3 <-> 16x16x4`):
     - Bounded latent space `z = 4.0 * tanh(raw / 4.0)` -> exact Q4.11 range `[-4, +4]`, zero KL collapse
     - Training encoder `LatentVAEEncoder` (not exported to 386)
     - Pure-integer ~374 KB Conv Decoder `LatentVAEDecoder` (`ch=(112, 64, 32)`, `gn_groups=16`,
       GroupNorm + SiLU + Bilinear 2x upsample + optional 128x128 `LateESRGAN128` tail)
  2. 11-Block `16x16x4` Latent Rectified Flow DiT (`LatentDiTV4`):
     - Patch size 2 (`16x16x4 -> 8x8 = 64` tokens, exact `N=64` softmax!)
     - `d=192`, `num_heads=3` (`head_dim=64`), `depth=11`, `mlp_dim=768`
     - RMSNorm + GELU + AdaLN-Single (1 shared `d -> 6*d` MLP + per-block `6*d` bias table)
     - Pure INT8 (`fmt=0`) `ConvV3 k=1` for all DiT blocks (~4.94 MB) + INT16 (`fmt=1`) patch/unpatch
  3. Total `PERSIAN.BIN v4` footprint: **~5.32 MB** (fits comfortably in 8 MB 386 RAM!).
"""
from __future__ import annotations

import io
import math
import os
import struct
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks_v3 import (
    LateESRGAN128,
    MAGIC,
    Q11_ONE,
    QConv2dV3,
    fake_quant_q411,
    make_shifted_rf_schedule,
    sinusoidal_t_emb,
)
from .export_v3 import _skip_conv, _skip_gn, write_conv_v3, write_gn_v3


# ---- Pure-Integer-Friendly RMSNorm ----
class RMSNorm1D(nn.Module):
    """Channel-first RMSNorm operating on (B, D, N) tensors, matching `v4_rmsnorm` in `persian_v4.h`."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D, N)
        rms = torch.sqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return (x / rms) * self.weight.view(1, -1, 1)


# ---- Plain ResBlock (for f=4 GAN-VAE Encoder & Pure-Integer Decoder) ----
class PlainResBlock(nn.Module):
    """GroupNorm + SiLU + Conv3x3 + GroupNorm + SiLU + Conv3x3 + optional 1x1 skip (NO AdaGN)."""

    def __init__(self, in_c: int, out_c: int, gn_groups: int = 16, quant_fmt: int = 0):
        super().__init__()
        self.gn1 = nn.GroupNorm(gn_groups, in_c, eps=1e-5)
        self.conv1 = QConv2dV3(in_c, out_c, 3, padding=1, quant_fmt=quant_fmt)
        self.gn2 = nn.GroupNorm(gn_groups, out_c, eps=1e-5)
        self.conv2 = QConv2dV3(out_c, out_c, 3, padding=1, quant_fmt=quant_fmt)
        self.skip_conv = QConv2dV3(in_c, out_c, 1, padding=0, quant_fmt=quant_fmt) if in_c != out_c else None
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip_conv(x) if self.skip_conv is not None else x
        h = self.conv1(F.silu(self.gn1(x)))
        h = self.conv2(F.silu(self.gn2(h)))
        return skip + h


# ---- f=4 GAN-VAE (64x64x3 <-> 16x16x4, bounded 4*tanh(z/4)) ----
class LatentVAEEncoder(nn.Module):
    """Training-only f=4 encoder: 64x64x3 -> 16x16x4 bounded by 4*tanh(z/4)."""

    def __init__(self, latent_c: int = 4, channels: Sequence[int] = (48, 96, 128), gn_groups: int = 16):
        super().__init__()
        c0, c1, c2 = channels
        self.in_conv = nn.Conv2d(3, c0, 3, padding=1)
        self.b0 = PlainResBlock(c0, c0, gn_groups=gn_groups)
        self.b1 = PlainResBlock(c0, c1, gn_groups=gn_groups)
        self.b2 = PlainResBlock(c1, c2, gn_groups=gn_groups)
        self.b3 = PlainResBlock(c2, c2, gn_groups=gn_groups)
        self.out_gn = nn.GroupNorm(gn_groups, c2, eps=1e-5)
        self.out_conv = nn.Conv2d(c2, latent_c, 3, padding=1)

    def forward(self, x64: torch.Tensor) -> torch.Tensor:
        h = self.in_conv(x64)
        h = self.b0(h)
        h = F.avg_pool2d(h, 2)  # 32x32
        h = self.b1(h)
        h = F.avg_pool2d(h, 2)  # 16x16
        h = self.b2(h)
        h = self.b3(h)
        raw = self.out_conv(F.silu(self.out_gn(h)))
        return 4.0 * torch.tanh(raw * 0.25)


class LatentVAEDecoder(nn.Module):
    """
    Pure-integer ~374 KB Conv Decoder (`16x16x4 -> 64x64x3`) matching `persian_v4.h`:
      dec_in(4 -> ch0, INT16) -> res0(ch0->ch0 @16) -> Bilinear2x ->
      res1(ch0->ch1 @32) -> Bilinear2x -> res2(ch1->ch2 @64) ->
      out_gn + SiLU + dec_out(ch2 -> 3, INT16) -> clamp [-1, 1]
    """

    def __init__(
        self,
        latent_c: int = 4,
        channels: Sequence[int] = (112, 64, 32),
        gn_groups: int = 16,
    ):
        super().__init__()
        self.latent_c = latent_c
        self.channels = tuple(channels)
        self.gn_groups = gn_groups
        c0, c1, c2 = self.channels

        self.dec_in = QConv2dV3(latent_c, c0, 3, padding=1, quant_fmt=1)
        self.res0 = PlainResBlock(c0, c0, gn_groups=gn_groups, quant_fmt=0)
        self.res1 = PlainResBlock(c0, c1, gn_groups=gn_groups, quant_fmt=0)
        self.res2 = PlainResBlock(c1, c2, gn_groups=gn_groups, quant_fmt=0)
        self.out_gn = nn.GroupNorm(gn_groups, c2, eps=1e-5)
        self.dec_out = QConv2dV3(c2, 3, 3, padding=1, quant_fmt=1)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QConv2dV3):
                m.qat = enabled

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_in(z)
        h = self.res0(h)  # 16x16
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)  # 32x32
        h = self.res1(h)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)  # 64x64
        h = self.res2(h)
        out = self.dec_out(F.silu(self.out_gn(h)))
        return out.clamp(-1.0, 1.0)


class LatentGANVAE(nn.Module):
    """Full f=4 Bounded GAN-VAE (`64x64x3 <-> 16x16x4`)."""

    def __init__(
        self,
        latent_c: int = 4,
        dec_channels: Sequence[int] = (112, 64, 32),
        gn_groups: int = 16,
    ):
        super().__init__()
        self.encoder = LatentVAEEncoder(latent_c=latent_c, gn_groups=gn_groups)
        self.decoder = LatentVAEDecoder(latent_c=latent_c, channels=dec_channels, gn_groups=gn_groups)

    def encode(self, x64: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
        z = self.encoder(x64)
        if self.training and noise_std > 0.0:
            z = (z + noise_std * torch.randn_like(z)).clamp(-4.0, 4.0)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x64: torch.Tensor, noise_std: float = 0.02) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x64, noise_std=noise_std)
        recon = self.decode(z)
        return recon, z


# ---- 11-Block 16x16x4 Latent Rectified Flow DiT (AdaLN-Single + RMSNorm + GELU) ----
class DiTBlockV4(nn.Module):
    """
    Single DiT block operating in channel-first layout (B, D, N=64) matching `persian_v4.h`:
      - AdaLN-Single: adds learned per-block `ada_bias[6*D]` to shared global modulation
      - RMSNorm1 -> (1 + scale_m) * h + shift_m -> 3-Head MHSA (d_h=64) -> x += gate_m * o_proj
      - RMSNorm2 -> (1 + scale_f) * h + shift_f -> MLP(D -> mlp_dim -> D, GELU) -> x += gate_f * mlp
    """

    def __init__(self, d_model: int = 192, num_heads: int = 3, mlp_dim: int = 768):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Per-block AdaLN-Single bias: [shift_m, scale_m, gate_m, shift_f, scale_f, gate_f]
        self.ada_bias = nn.Parameter(torch.zeros(6 * d_model))
        self.norm1 = RMSNorm1D(d_model)
        self.qkv_proj = QConv2dV3(d_model, 3 * d_model, 1, padding=0, quant_fmt=0)
        self.o_proj = QConv2dV3(d_model, d_model, 1, padding=0, quant_fmt=0)

        self.norm2 = RMSNorm1D(d_model)
        self.mlp_fc1 = QConv2dV3(d_model, mlp_dim, 1, padding=0, quant_fmt=0)
        self.mlp_fc2 = QConv2dV3(mlp_dim, d_model, 1, padding=0, quant_fmt=0)

        nn.init.zeros_(self.o_proj.weight)
        nn.init.zeros_(self.o_proj.bias)
        nn.init.zeros_(self.mlp_fc2.weight)
        nn.init.zeros_(self.mlp_fc2.bias)

    def _conv1x1(self, conv: QConv2dV3, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, N) -> (B, C, 1, N) -> conv1x1 -> (B, Cout, N)
        return conv(x.unsqueeze(2)).squeeze(2)

    def forward(self, x: torch.Tensor, global_ada: torch.Tensor) -> torch.Tensor:
        b, d, n = x.shape
        ada = global_ada + self.ada_bias.unsqueeze(0)  # (B, 6*D)
        shift_m, scale_m, gate_m, shift_f, scale_f, gate_f = ada.chunk(6, dim=1)

        # Self-Attention branch
        h = self.norm1(x)
        h = (1.0 + scale_m.unsqueeze(-1)) * h + shift_m.unsqueeze(-1)
        qkv = self._conv1x1(self.qkv_proj, h).view(b, 3, self.num_heads, self.head_dim, n)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, H, Dh, N)
        scores = torch.matmul(q.transpose(-2, -1), k) * (1.0 / math.sqrt(float(self.head_dim)))
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(v, attn.transpose(-2, -1)).reshape(b, d, n)
        x = x + gate_m.unsqueeze(-1) * self._conv1x1(self.o_proj, ctx)

        # Feed-Forward MLP branch (GELU)
        h = self.norm2(x)
        h = (1.0 + scale_f.unsqueeze(-1)) * h + shift_f.unsqueeze(-1)
        h = F.gelu(self._conv1x1(self.mlp_fc1, h), approximate="tanh")
        x = x + gate_f.unsqueeze(-1) * self._conv1x1(self.mlp_fc2, h)
        return x


class LatentDiTV4(nn.Module):
    """
    11-block Latent Rectified Flow DiT (`16x16x4`, patch=2 -> N=64, d=192, 3 heads x 64, mlp=768).
    Matches `PERSIAN.BIN v4` (`version=4`) byte-for-byte.
    """

    def __init__(
        self,
        latent_h: int = 16,
        latent_w: int = 16,
        latent_c: int = 4,
        patch_size: int = 2,
        d_model: int = 192,
        num_heads: int = 3,
        depth: int = 11,
        mlp_dim: int = 768,
        num_classes: int = 3,
    ):
        super().__init__()
        self.latent_h = latent_h
        self.latent_w = latent_w
        self.latent_c = latent_c
        self.patch_size = patch_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = depth
        self.mlp_dim = mlp_dim
        self.num_classes = num_classes

        self.n_tokens = (latent_h // patch_size) * (latent_w // patch_size)
        self.patch_dim = latent_c * patch_size * patch_size

        # AdaLN-Single conditioning
        self.t_fc1 = QConv2dV3(64, d_model, 1, padding=0, quant_fmt=0)
        self.t_fc2 = QConv2dV3(d_model, d_model, 1, padding=0, quant_fmt=0)
        self.class_emb = nn.Embedding(num_classes, d_model)
        self.adaln_global = QConv2dV3(d_model, 6 * d_model, 1, padding=0, quant_fmt=0)
        nn.init.zeros_(self.adaln_global.weight)
        nn.init.zeros_(self.adaln_global.bias)

        # Patchify + channel-first 2D positional embedding (D, N)
        self.patch_proj = QConv2dV3(self.patch_dim, d_model, 1, padding=0, quant_fmt=1)
        self.pos_emb = nn.Parameter(torch.randn(d_model, self.n_tokens) * 0.02)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [DiTBlockV4(d_model=d_model, num_heads=num_heads, mlp_dim=mlp_dim) for _ in range(depth)]
        )

        # Final AdaLN ([shift, scale]) + RMSNorm + INT16 unpatchify
        self.final_ada = QConv2dV3(d_model, 2 * d_model, 1, padding=0, quant_fmt=0)
        self.final_norm = RMSNorm1D(d_model)
        self.final_proj = QConv2dV3(d_model, self.patch_dim, 1, padding=0, quant_fmt=1)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QConv2dV3):
                m.qat = enabled

    def forward(self, z: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        # 1. AdaLN-Single time + class conditioning
        t_sin = sinusoidal_t_emb(t, 64).unsqueeze(-1).unsqueeze(-1)
        th = F.silu(self.t_fc1(t_sin))
        t_emb = self.t_fc2(th).squeeze(-1).squeeze(-1) + self.class_emb(y)
        t_silu = F.silu(t_emb).unsqueeze(-1).unsqueeze(-1)
        global_ada = self.adaln_global(t_silu).squeeze(-1).squeeze(-1)  # (B, 6*D)

        # 2. Patchify: (B, C, H, W) -> PixelUnshuffle -> (B, C*p*p, H/p, W/p) -> (B, D, N)
        patches = F.pixel_unshuffle(z, self.patch_size)
        h = self.patch_proj(patches).view(b, self.d_model, self.n_tokens) + self.pos_emb.unsqueeze(0)

        # 3. 11 DiT blocks
        for blk in self.blocks:
            h = blk(h, global_ada)

        # 4. Final AdaLN ([shift, scale]) + RMSNorm + Unpatchify
        f_ada = self.final_ada(t_silu).squeeze(-1).squeeze(-1)
        f_shift, f_scale = f_ada.chunk(2, dim=1)
        h = (1.0 + f_scale.unsqueeze(-1)) * self.final_norm(h) + f_shift.unsqueeze(-1)
        out = self.final_proj(h.unsqueeze(2)).squeeze(2)
        out = out.view(b, self.patch_dim, self.latent_h // self.patch_size, self.latent_w // self.patch_size)
        return F.pixel_shuffle(out, self.patch_size)


# ---- Sampling Helper for v4 Latent DiT + VAE Decoder ----
@torch.no_grad()
def sample_rf_v4(
    dit: LatentDiTV4,
    decoder: LatentVAEDecoder,
    n_samples: int,
    device: torch.device,
    steps: int = 25,
    shift: float = 2.0,
    cfg_scale: float = 2.5,
    cfg_tmin: float = 0.15,
    cfg_tmax: float = 0.85,
    solver: str = "heun",
    seed: int = 42,
    class_id: int = 1,
    esr128: Optional[LateESRGAN128] = None,
    return_tensor: bool = False,
):
    dit.eval()
    decoder.eval()
    if esr128 is not None:
        esr128.eval()

    g = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((n_samples, dit.latent_c, dit.latent_h, dit.latent_w), generator=g, device=device)
    y_c = torch.full((n_samples,), int(class_id), device=device, dtype=torch.long)
    y_u = torch.full((n_samples,), 2, device=device, dtype=torch.long)
    ts = make_shifted_rf_schedule(steps, shift=shift)

    def eval_v(z_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        t_t = torch.full((n_samples,), float(t_val), device=device, dtype=torch.float32)
        if cfg_scale > 1.0 and cfg_tmin <= t_val <= cfg_tmax:
            vu = dit(z_cur, t_t, y_u)
            vc = dit(z_cur, t_t, y_c)
            return vu + cfg_scale * (vc - vu)
        return dit(z_cur, t_t, y_c)

    for s in range(steps):
        t_cur, t_next = float(ts[s]), float(ts[s + 1])
        dt = t_cur - t_next
        if solver == "heun" and s < steps - 1:
            v1 = eval_v(z, t_cur)
            v2 = eval_v(z - dt * v1, t_next)
            z = z - 0.5 * dt * (v1 + v2)
        else:
            z = z - dt * eval_v(z, t_cur)

    img = decoder(z.clamp(-4.0, 4.0))
    if esr128 is not None:
        img = esr128(img)
    if return_tensor:
        return img
    return ((img.clamp(-1.0, 1.0) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()


# ---- PERSIAN.BIN v4 Serializer & Verifier (matches #183/#185 & persian_v4.h) ----
def _write_q11_i16(f, tensor: torch.Tensor) -> None:
    arr = np.clip(np.round(tensor.detach().float().cpu().numpy() * Q11_ONE), -32768, 32767).astype("<i2")
    f.write(arr.tobytes())


def _write_plain_resblock_v4(f, rb: PlainResBlock) -> None:
    write_gn_v3(f, rb.gn1)
    write_conv_v3(f, rb.conv1)
    write_gn_v3(f, rb.gn2)
    write_conv_v3(f, rb.conv2)
    if rb.skip_conv is not None:
        write_conv_v3(f, rb.skip_conv)


def serialize_v4_bytes(
    dit: LatentDiTV4,
    decoder: LatentVAEDecoder,
    rf_steps: int = 25,
    shift: float = 2.0,
    solver: int = 2,
    cfg_scale: float = 2.5,
    cfg_tmin: float = 0.15,
    cfg_tmax: float = 0.85,
    esr128: Optional[LateESRGAN128] = None,
) -> bytes:
    """Serialize `PERSIAN.BIN v4` (version=4) to bytes."""
    dit_cpu = dit.eval().cpu()
    dec_cpu = decoder.eval().cpu()
    flags_v4 = 1 if esr128 is not None else 0

    buf = io.BytesIO()
    buf.write(MAGIC)
    buf.write(
        struct.pack(
            "<20I",
            4,  # version=4
            rf_steps,
            solver,
            dit_cpu.latent_h,
            dit_cpu.latent_w,
            dit_cpu.latent_c,
            dit_cpu.patch_size,
            dit_cpu.d_model,
            dit_cpu.num_heads,
            dit_cpu.depth,
            dit_cpu.mlp_dim,
            dit_cpu.num_classes,
            int(round(cfg_scale * 256.0)),
            int(round(cfg_tmin * 65536.0)),
            int(round(cfg_tmax * 65536.0)),
            dec_cpu.channels[0],
            dec_cpu.channels[1],
            dec_cpu.channels[2],
            dec_cpu.gn_groups,
            flags_v4,
        )
    )

    # Schedule
    ts = make_shifted_rf_schedule(rf_steps, shift=shift)
    t_q16 = np.clip(np.round(ts * 65536.0), 0, 65536).astype("<u4")
    t_sin = sinusoidal_t_emb(torch.from_numpy(ts.astype(np.float32)), 64).numpy()
    t_sin_q11 = np.clip(np.round(t_sin * Q11_ONE), -32768, 32767).astype("<i2")
    buf.write(t_q16.tobytes())
    buf.write(t_sin_q11.tobytes())

    # AdaLN-Single conditioning
    write_conv_v3(buf, dit_cpu.t_fc1)
    write_conv_v3(buf, dit_cpu.t_fc2)
    _write_q11_i16(buf, dit_cpu.class_emb.weight)
    write_conv_v3(buf, dit_cpu.adaln_global)

    # Patchify + pos_emb (channel-first [D, N])
    write_conv_v3(buf, dit_cpu.patch_proj)
    _write_q11_i16(buf, dit_cpu.pos_emb)

    # DiT Blocks
    for blk in dit_cpu.blocks:
        _write_q11_i16(buf, blk.ada_bias)
        _write_q11_i16(buf, blk.norm1.weight)
        write_conv_v3(buf, blk.qkv_proj)
        write_conv_v3(buf, blk.o_proj)
        _write_q11_i16(buf, blk.norm2.weight)
        write_conv_v3(buf, blk.mlp_fc1)
        write_conv_v3(buf, blk.mlp_fc2)

    # Final head
    write_conv_v3(buf, dit_cpu.final_ada)
    _write_q11_i16(buf, dit_cpu.final_norm.weight)
    write_conv_v3(buf, dit_cpu.final_proj)

    # Pure-integer f=4 VAE Decoder
    write_conv_v3(buf, dec_cpu.dec_in)
    _write_plain_resblock_v4(buf, dec_cpu.res0)
    _write_plain_resblock_v4(buf, dec_cpu.res1)
    _write_plain_resblock_v4(buf, dec_cpu.res2)
    write_gn_v3(buf, dec_cpu.out_gn)
    write_conv_v3(buf, dec_cpu.dec_out)

    # Optional 128x128 Late-PixelShuffle tail
    if esr128 is not None:
        for blk in esr128.eval().cpu().conv_list():
            write_conv_v3(buf, blk)

    return buf.getvalue()


def export_v4_bin(
    dit: LatentDiTV4,
    decoder: LatentVAEDecoder,
    out_path: str,
    rf_steps: int = 25,
    shift: float = 2.0,
    solver: int = 2,
    cfg_scale: float = 2.5,
    cfg_tmin: float = 0.15,
    cfg_tmax: float = 0.85,
    esr128: Optional[LateESRGAN128] = None,
) -> float:
    payload = serialize_v4_bytes(
        dit=dit,
        decoder=decoder,
        rf_steps=rf_steps,
        shift=shift,
        solver=solver,
        cfg_scale=cfg_scale,
        cfg_tmin=cfg_tmin,
        cfg_tmax=cfg_tmax,
        esr128=esr128,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(payload)
    size_kb = len(payload) / 1024.0
    print(
        f"Wrote {out_path} (v4 LatentDiT, L={dit.depth}, d={dit.d_model}, steps={rf_steps}, "
        f"flags_v4={1 if esr128 else 0}): {size_kb:.1f} KB",
        flush=True,
    )
    return round(size_kb, 1)


def _skip_plain_resblock(buf: bytes, off: int, in_c: int, out_c: int) -> int:
    off = _skip_gn(buf, off, in_c)
    off, _ = _skip_conv(buf, off)
    off = _skip_gn(buf, off, out_c)
    off, _ = _skip_conv(buf, off)
    if in_c != out_c:
        off, _ = _skip_conv(buf, off)
    return off


def verify_v4_bytes(buf: bytes) -> Dict[str, int]:
    """Parse a PERSIAN.BIN v4 buffer end-to-end and assert exact byte-count EOF alignment."""
    assert buf[:8] == MAGIC, "Bad magic"
    hdr = struct.unpack_from("<20I", buf, 8)
    (
        ver, rf_steps, solver, lh, lw, lc, ps, d_model, n_heads, depth, mlp_dim,
        num_classes, cfg_q8, tmin_q16, tmax_q16, vch0, vch1, vch2, vgn, flags_v4,
    ) = hdr
    assert ver == 4, f"Expected version=4, got {ver}"
    n_tokens = (lh // ps) * (lw // ps)
    off = 88

    t_cnt = rf_steps + 1
    off += t_cnt * 4 + t_cnt * 64 * 2

    off, _ = _skip_conv(buf, off)  # t_fc1
    off, _ = _skip_conv(buf, off)  # t_fc2
    off += num_classes * d_model * 2
    off, _ = _skip_conv(buf, off)  # adaln_global

    off, _ = _skip_conv(buf, off)  # patch_proj
    off += d_model * n_tokens * 2  # pos_emb

    for _ in range(depth):
        off += 6 * d_model * 2     # ada_bias
        off += d_model * 2         # norm1
        off, _ = _skip_conv(buf, off)  # qkv
        off, _ = _skip_conv(buf, off)  # o_proj
        off += d_model * 2         # norm2
        off, _ = _skip_conv(buf, off)  # mlp_fc1
        off, _ = _skip_conv(buf, off)  # mlp_fc2

    off, _ = _skip_conv(buf, off)  # final_ada
    off += d_model * 2             # final_norm
    off, _ = _skip_conv(buf, off)  # final_proj
    dit_end = off

    off, _ = _skip_conv(buf, off)  # dec_in
    off = _skip_plain_resblock(buf, off, vch0, vch0)
    off = _skip_plain_resblock(buf, off, vch0, vch1)
    off = _skip_plain_resblock(buf, off, vch1, vch2)
    off = _skip_gn(buf, off, vch2)
    off, _ = _skip_conv(buf, off)  # dec_out
    vae_bytes = off - dit_end

    if flags_v4 & 1:
        for _ in range(5):
            off, _ = _skip_conv(buf, off)

    assert off == len(buf), f"v4 EOF mismatch: parsed {off} vs len {len(buf)}"
    return {
        "version": ver,
        "rf_steps": rf_steps,
        "depth": depth,
        "d_model": d_model,
        "flags_v4": flags_v4,
        "dit_bytes": dit_end,
        "vae_bytes": vae_bytes,
        "total_bytes": len(buf),
    }


def verify_v4_bin(path: str) -> Dict[str, int]:
    with open(path, "rb") as f:
        return verify_v4_bytes(f.read())
