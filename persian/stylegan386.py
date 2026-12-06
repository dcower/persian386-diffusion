"""
PERSIAN386 v5 — Single-Pass 128x128 Pure-Integer R3GAN / StyleGAN2-ADA (`persian/stylegan386.py`).

100% bit-aligned with `persian_v5.h` (`PERSIAN.BIN v5`, version=5, locked #224):
  - Header: `8B "PCAT386\\0"` + `<16I`:
      `[5, z_dim=128, w_dim=256, map_layers=4, num_classes, n_stages=6, ch0..ch5, blk_counts_nibbles, trunc_psi_q8, flags_v5, 0]`
  - Mapping MLP: `z -> map_fc[0] + class_emb[cls_id] -> SiLU -> map_fc[1..L-1] -> w_avg truncation -> w_silu`
  - Progressive Synthesis (`4x4 -> 8 -> 16 -> 32 -> 64 -> 128`):
      * `up_proj(ch[s-1] -> ch[s], 1x1)` BEFORE `Bilinear 2x` (zero skip_conv, 4x fewer upsample MACs!)
      * `StyleResBlockV5(c -> c)`: per-pixel **Channel-RMSNorm** (`eps=1e-5`, 100% bit-exact strip tiling!)
        + `SiLU` + `conv1(3x3)` + `Channel-RMSNorm` + `ada_proj(w_dim -> 2*c [shift, scale])`
        + `SiLU` + `conv2(3x3)` + residual `x + h`
      * `NF4-blk36` on deep stages (`s <= 2`), `INT8` on `s >= 3`, `INT16` boundary `to_rgb(3x3)`
  - **1 single forward pass**: ~5.4 MB weights, < 6.7 MB 386 RAM, < 50ms in browser WASM (live latent morphing!).
  - Includes R3GAN training utilities: `R3GANDiscriminator128`, `rpgan_d_loss`, `rpgan_g_loss`,
    `zero_centered_gp` (R1/R2), and `ada_diff_augment`.
"""
from __future__ import annotations

import io
import os
import struct
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks_v3 import MAGIC, NF4_FLOAT_NP, Q11_ONE, QConv2dV3
from .export_v3 import _skip_conv, write_conv_v3


# ---- Per-Pixel Channel-RMSNorm (100% Strip-Tiling Exact for 64x64 & 128x128!) ----
class ChannelRMSNorm2D(nn.Module):
    """Per-pixel RMSNorm across channels on (B, C, H, W), matching `v5_rmsnorm` in `persian_v5.h`."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return (x / rms) * self.weight.view(1, -1, 1, 1)


# ---- Style-Modulated Residual Block (in_c == out_c == c, matches persian_v5.h #224) ----
class StyleResBlockV5(nn.Module):
    """
    R3GAN / StyleGAN residual block matching `StyleResBlockV5` in `persian_v5.h`:
      h = conv1(SiLU(norm1(x)))
      shift, scale = ada_proj(w_silu).chunk(2)
      h = conv2(SiLU((1 + scale) * norm2(h) + shift))
      return x + h
    """

    def __init__(self, c: int, w_dim: int = 256, use_nf4: bool = False):
        super().__init__()
        fmt = 2 if (use_nf4 and c % 4 == 0) else 0
        self.norm1 = ChannelRMSNorm2D(c)
        self.conv1 = QConv2dV3(c, c, 3, padding=1, quant_fmt=fmt)
        self.norm2 = ChannelRMSNorm2D(c)
        self.ada_proj = QConv2dV3(w_dim, 2 * c, 1, padding=0, quant_fmt=0)
        self.conv2 = QConv2dV3(c, c, 3, padding=1, quant_fmt=fmt)

        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(
        self, x: torch.Tensor, w_silu: torch.Tensor, codebook: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)), codebook)
        h = self.norm2(h)
        ada = self.ada_proj(w_silu.unsqueeze(-1).unsqueeze(-1), codebook)
        shift, scale = ada.chunk(2, dim=1)  # [shift, scale] matching persian_v5.h
        h = F.silu((1.0 + scale) * h + shift)
        h = self.conv2(h, codebook)
        return x + h


# ---- Single-Pass 128x128 Pure-Integer R3GAN / StyleGAN Generator ----
class StyleGAN386V5(nn.Module):
    """
    Single-pass 128x128 R3GAN / StyleGAN2-ADA Generator matching `ModelV5` in `persian_v5.h` (#224).
    Default widths `(320, 256, 192, 128, 64, 32)` with `blk_counts=(2, 2, 2, 2, 2, 1)` pack
    ~9.2M params into ~5.45 MB (< 6.7 MB total 386 RAM with 64²/128² strip tiling!).
    """

    def __init__(
        self,
        z_dim: int = 128,
        w_dim: int = 256,
        map_layers: int = 4,
        num_classes: int = 8,
        channels: Sequence[int] = (320, 256, 192, 128, 64, 32),
        blk_counts: Sequence[int] = (2, 2, 2, 2, 2, 1),
        nf4_stages: int = 3,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.map_layers = map_layers
        self.num_classes = num_classes
        self.channels = tuple(channels)
        self.blk_counts = tuple(blk_counts)
        self.n_stages = len(self.channels)
        self.out_res = 4 << (self.n_stages - 1)
        assert len(self.blk_counts) == self.n_stages and self.n_stages <= 6
        self.register_buffer("nf4_codebook", torch.from_numpy(NF4_FLOAT_NP))
        self.register_buffer("w_avg", torch.zeros(w_dim))

        # Mapping network: z -> w
        self.class_emb = nn.Embedding(num_classes, w_dim)
        self.map_fcs = nn.ModuleList()
        for i in range(map_layers):
            ic = z_dim if i == 0 else w_dim
            self.map_fcs.append(QConv2dV3(ic, w_dim, 1, padding=0, quant_fmt=0))

        # Learned 4x4 synthesis seed
        self.const_4x4 = nn.Parameter(torch.randn(self.channels[0], 4, 4) * 0.1)

        # Progressive synthesis stages (4 -> 8 -> 16 -> 32 -> 64 -> 128)
        self.up_projs = nn.ModuleList()
        self.stages = nn.ModuleList()
        for s in range(self.n_stages):
            if s > 0 and self.channels[s - 1] != self.channels[s]:
                self.up_projs.append(QConv2dV3(self.channels[s - 1], self.channels[s], 1, padding=0, quant_fmt=0))
            else:
                self.up_projs.append(nn.Identity())
            use_nf4 = s < nf4_stages
            self.stages.append(
                nn.ModuleList(
                    [StyleResBlockV5(self.channels[s], w_dim=w_dim, use_nf4=use_nf4) for _ in range(self.blk_counts[s])]
                )
            )

        self.out_norm = ChannelRMSNorm2D(self.channels[-1])
        self.to_rgb = QConv2dV3(self.channels[-1], 3, 3, padding=1, quant_fmt=1)
        nn.init.zeros_(self.to_rgb.weight)
        nn.init.zeros_(self.to_rgb.bias)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QConv2dV3):
                m.qat = enabled

    def map_latent(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        trunc_psi: float = 1.0,
        update_w_avg: bool = False,
    ) -> torch.Tensor:
        cb = self.nf4_codebook
        h = self.map_fcs[0](z.unsqueeze(-1).unsqueeze(-1), cb).squeeze(-1).squeeze(-1)
        h = h + self.class_emb(y)
        for i in range(1, self.map_layers):
            h = F.silu(h)
            h = self.map_fcs[i](h.unsqueeze(-1).unsqueeze(-1), cb).squeeze(-1).squeeze(-1)
        if update_w_avg and self.training:
            with torch.no_grad():
                self.w_avg.lerp_(h.detach().mean(dim=0), 0.01)
        if trunc_psi < 1.0:
            h = self.w_avg.unsqueeze(0) + trunc_psi * (h - self.w_avg.unsqueeze(0))
        return h

    def synthesize(self, w: torch.Tensor) -> torch.Tensor:
        cb = self.nf4_codebook
        b = w.shape[0]
        w_silu = F.silu(w)
        h = self.const_4x4.unsqueeze(0).expand(b, -1, -1, -1).contiguous()
        for s in range(self.n_stages):
            if s > 0:
                if not isinstance(self.up_projs[s], nn.Identity):
                    h = self.up_projs[s](h, cb)
                h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
            for blk in self.stages[s]:
                h = blk(h, w_silu, cb)
        rgb = self.to_rgb(F.silu(self.out_norm(h)), cb)
        return rgb.clamp(-1.0, 1.0)

    def forward(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        trunc_psi: float = 1.0,
        update_w_avg: bool = False,
    ) -> torch.Tensor:
        w = self.map_latent(z, y, trunc_psi=trunc_psi, update_w_avg=update_w_avg)
        return self.synthesize(w)


# ---- R3GAN Training Utilities (RpGAN + R1/R2 + ADA Diff-Augment + Discriminator) ----
class _DiscResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.c1 = nn.Conv2d(in_c, in_c, 3, padding=1)
        self.c2 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c2(F.silu(self.c1(F.silu(x))))
        out = (self.skip(x) + h) * 0.70710678
        return F.avg_pool2d(out, 2)


class R3GANDiscriminator128(nn.Module):
    """Class-conditional ResNet Discriminator for 128x128 R3GAN (RpGAN + R1/R2)."""

    def __init__(self, num_classes: int = 8, channels: Sequence[int] = (32, 64, 128, 192, 256, 256)):
        super().__init__()
        self.from_rgb = nn.Conv2d(3, channels[0], 3, padding=1)
        self.blocks = nn.ModuleList(
            [_DiscResBlock(channels[i], channels[i + 1]) for i in range(len(channels) - 1)]
        )
        c_last = channels[-1]
        self.head = nn.Linear(c_last * 4 * 4, c_last)
        self.out_scalar = nn.Linear(c_last, 1)
        self.cls_proj = nn.Embedding(num_classes, c_last)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.from_rgb(x)
        for blk in self.blocks:
            h = blk(h)  # 128->64->32->16->8->4
        feat = F.silu(self.head(h.flatten(1)))
        logit = self.out_scalar(feat).squeeze(-1)
        cond = (feat * self.cls_proj(y)).sum(dim=-1) / (feat.shape[-1] ** 0.5)
        return logit + cond


def rpgan_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """R3GAN Relativistic Pairing Discriminator loss: E[softplus(-(D(real) - D(fake)))]."""
    return F.softplus(-(real_logits - fake_logits)).mean()


def rpgan_g_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """R3GAN Relativistic Pairing Generator loss: E[softplus(-(D(fake) - D(real)))]."""
    return F.softplus(-(fake_logits - real_logits.detach())).mean()


def zero_centered_gp(logits: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Zero-centered R1 or R2 gradient penalty: E[||grad_x D(x)||_2^2]."""
    (grads,) = torch.autograd.grad(
        outputs=logits.sum(), inputs=inputs, create_graph=True, retain_graph=True, only_inputs=True
    )
    return grads.pow(2).flatten(1).sum(dim=1).mean()


def ada_diff_augment(x: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """Differentiable ADA augmentation (hflip + mild color/saturation jitter) for aligned Persian faces."""
    if p <= 0.0:
        return x
    b = x.shape[0]
    dev = x.device
    m_flip = torch.rand((b, 1, 1, 1), device=dev) < (0.5 * p)
    out = torch.where(m_flip, torch.flip(x, dims=[3]), x)
    m_col = (torch.rand((b, 1, 1, 1), device=dev) < p).float()
    gain = 1.0 + m_col * (torch.rand((b, 1, 1, 1), device=dev) * 0.24 - 0.12)
    bias = m_col * (torch.rand((b, 1, 1, 1), device=dev) * 0.16 - 0.08)
    out = out * gain + bias
    mean_rgb = out.mean(dim=1, keepdim=True)
    sat = 1.0 + m_col * (torch.rand((b, 1, 1, 1), device=dev) * 0.30 - 0.15)
    return (mean_rgb + sat * (out - mean_rgb)).clamp(-1.0, 1.0)


# ---- Sampling Helper ----
@torch.no_grad()
def sample_r3gan_v5(
    model: StyleGAN386V5,
    n_samples: int,
    device: torch.device,
    seed: int = 42,
    class_id: int = 1,
    trunc_psi: float = 0.70,
    return_tensor: bool = False,
):
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((n_samples, model.z_dim), generator=g, device=device)
    y = torch.full((n_samples,), int(class_id), device=device, dtype=torch.long)
    imgs = model(z, y, trunc_psi=trunc_psi, update_w_avg=False)
    if return_tensor:
        return imgs
    return ((imgs.clamp(-1.0, 1.0) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()


# ---- PERSIAN.BIN v5 Serializer & Verifier (100% bit-exact with persian_v5.h #224!) ----
def _write_q11_i16(f, tensor: torch.Tensor) -> None:
    arr = np.clip(np.round(tensor.detach().float().cpu().numpy() * Q11_ONE), -32768, 32767).astype("<i2")
    f.write(arr.tobytes())


def _pack_blk_nibbles(blk_counts: Sequence[int]) -> int:
    val = 0
    for s, cnt in enumerate(blk_counts):
        assert 0 < cnt <= 4
        val |= int(cnt) << (4 * s)
    return val


def _unpack_blk_nibbles(val: int, n_stages: int) -> Tuple[int, ...]:
    if val <= 15:
        return tuple([val] * n_stages)
    return tuple((val >> (4 * s)) & 0xF for s in range(n_stages))


def serialize_v5_bytes(
    model: StyleGAN386V5,
    trunc_psi: float = 0.70,
    flags_v5: int = 0,
) -> bytes:
    """Serialize `PERSIAN.BIN v5` (version=5) matching `v5_init_model` in `persian_v5.h` byte-for-byte."""
    m = model.eval().cpu()
    ch_pad = list(m.channels) + [0] * (6 - m.n_stages)
    nibbles = _pack_blk_nibbles(m.blk_counts)

    buf = io.BytesIO()
    buf.write(MAGIC)
    buf.write(
        struct.pack(
            "<16I",
            5,  # version=5
            m.z_dim,
            m.w_dim,
            m.map_layers,
            m.num_classes,
            m.n_stages,
            ch_pad[0],
            ch_pad[1],
            ch_pad[2],
            ch_pad[3],
            ch_pad[4],
            ch_pad[5],
            nibbles,
            int(round(trunc_psi * 256.0)),
            flags_v5,
            0,  # reserved
        )
    )

    # Mapping net
    _write_q11_i16(buf, m.class_emb.weight)
    _write_q11_i16(buf, m.w_avg)
    for fc in m.map_fcs:
        write_conv_v3(buf, fc)

    # Synthesis stages
    _write_q11_i16(buf, m.const_4x4)
    for s in range(m.n_stages):
        if s > 0 and m.channels[s - 1] != m.channels[s]:
            write_conv_v3(buf, m.up_projs[s])
        for blk in m.stages[s]:
            _write_q11_i16(buf, blk.norm1.weight)
            write_conv_v3(buf, blk.conv1)
            _write_q11_i16(buf, blk.norm2.weight)
            write_conv_v3(buf, blk.ada_proj)
            write_conv_v3(buf, blk.conv2)

    # Output head
    _write_q11_i16(buf, m.out_norm.weight)
    write_conv_v3(buf, m.to_rgb)
    return buf.getvalue()


def export_v5_bin(
    model: StyleGAN386V5,
    out_path: str,
    trunc_psi: float = 0.70,
    flags_v5: int = 0,
) -> float:
    payload = serialize_v5_bytes(model, trunc_psi=trunc_psi, flags_v5=flags_v5)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(payload)
    size_kb = len(payload) / 1024.0
    print(
        f"Wrote {out_path} (v5 R3GAN-{model.out_res}, ch={model.channels}, blks={model.blk_counts}, "
        f"psi={trunc_psi:.2f}, classes={model.num_classes}): {size_kb:.1f} KB",
        flush=True,
    )
    return round(size_kb, 1)


def verify_v5_bytes(buf: bytes) -> Dict[str, int]:
    """Parse a PERSIAN.BIN v5 buffer mirroring `v5_init_model` and assert exact EOF alignment."""
    assert buf[:8] == MAGIC, "Bad magic"
    hdr = struct.unpack_from("<16I", buf, 8)
    (
        ver, z_dim, w_dim, map_layers, num_classes, n_stages,
        c0, c1, c2, c3, c4, c5, nibbles, trunc_psi_q8, flags_v5, _res,
    ) = hdr
    assert ver == 5, f"Expected version=5, got {ver}"
    if num_classes == 0:
        num_classes = 3
    ch = (c0, c1, c2, c3, c4, c5)[:n_stages]
    blks = _unpack_blk_nibbles(nibbles, n_stages)
    off = 72

    off += num_classes * w_dim * 2  # class_emb
    off += w_dim * 2                # w_avg
    for _ in range(map_layers):
        off, _ = _skip_conv(buf, off)
    map_end = off

    off += ch[0] * 16 * 2           # const_4x4
    for s in range(n_stages):
        if s > 0 and ch[s - 1] != ch[s]:
            off, _ = _skip_conv(buf, off)  # up_proj
        for _ in range(blks[s]):
            off += ch[s] * 2               # norm1
            off, _ = _skip_conv(buf, off)  # conv1
            off += ch[s] * 2               # norm2
            off, _ = _skip_conv(buf, off)  # ada_proj
            off, _ = _skip_conv(buf, off)  # conv2

    off += ch[-1] * 2               # out_norm
    off, _ = _skip_conv(buf, off)   # to_rgb
    assert off == len(buf), f"v5 EOF mismatch: parsed {off} vs len {len(buf)}"
    return {
        "version": ver,
        "out_res": 4 << (n_stages - 1),
        "num_classes": num_classes,
        "map_bytes": map_end - 72,
        "synth_bytes": len(buf) - map_end,
        "total_bytes": len(buf),
    }


def verify_v5_bin(path: str) -> Dict[str, int]:
    with open(path, "rb") as f:
        return verify_v5_bytes(f.read())
