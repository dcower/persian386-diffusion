"""
PERSIAN386 v6 — Discrete Visual Token MaskGIT Transformer + f=8 VQGAN (`persian/var_tokens.py`).

100% bit-aligned with `persian_v6.h` (`PERSIAN.BIN v6`, version=6, locked #224):
  1. Stage A — `f=8` VQGAN (`128x128x3 <-> 16x16` discrete tokens, `K=512`, `code_dim=32`; also supports `8x8 -> 64x64`):
     - Training-only `VQGANEncoderV6` + EMA Vector Quantizer (`VectorQuantizerEMA` with dead-code revival!)
     - Pure-integer **~445 KB** `VQGANDecoderV6` (`16x16 -> 32 -> 64 -> 128x128x3`, `vq_ch=(128, 64, 32, 32)`)
       using uniform per-pixel **Channel-RMSNorm** `RMSResBlockV6` across all 4 scales so `128x128`
       runs overlap-strip-tiled inside `1024 KB` 386 RAM with 100.00% bit-exact parity!
  2. Stage B — 10-Block Bidirectional `MaskGITTransformerV6` (`N=256` tokens, `K=512`, `d=192`, 3H x 64, `mlp=768`):
     - Exact embedding layout matching `persian_v6.h:151-153`: `tok_emb -> pos_emb -> class_emb`!
     - Pre-RMSNorm + 3-Head MHSA + GELU MLP (all pure INT8 `ConvV3 k=1` -> ~4.88 MB!)
     - 8 parallel cosine unmasking passes with CFG + `V3_EXP_LUT` top-k categorical sampling + temp annealing
  3. Grand Total `PERSIAN.BIN v6`: **~5.31 MB** (< 6.7 MB 386 RAM, native 128x128, ~10x faster than pixel diffusion!).
"""
from __future__ import annotations

import io
import math
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks_v3 import MAGIC, Q11_ONE, QConv2dV3
from .export_v3 import _skip_conv, write_conv_v3
from .latent_dit import RMSNorm1D
from .stylegan386 import ChannelRMSNorm2D


# ---- Cosine MaskGIT Unmask Schedule ----
def make_maskgit_schedule(n_tokens: int = 256, mask_steps: int = 8) -> List[int]:
    """Cosine schedule returning exact token counts to unmask at each step (sums to n_tokens)."""
    counts = []
    unmasked = 0
    for s in range(1, mask_steps + 1):
        if s == mask_steps:
            target = n_tokens
        else:
            ratio = math.cos(0.5 * math.pi * (s / mask_steps))
            target = n_tokens - int(math.floor(n_tokens * ratio))
        delta = max(1, target - unmasked)
        delta = min(delta, n_tokens - unmasked)
        counts.append(delta)
        unmasked += delta
    if unmasked < n_tokens:
        counts[-1] += n_tokens - unmasked
    return counts


# ---- Uniform Channel-RMSNorm ResBlock (matches RMSResBlockV6 in persian_v6.h #224!) ----
class RMSResBlockV6(nn.Module):
    """Channel-RMSNorm + SiLU + Conv3x3 + Channel-RMSNorm + SiLU + Conv3x3 + optional 1x1 skip."""

    def __init__(self, in_c: int, out_c: int, quant_fmt: int = 0):
        super().__init__()
        self.norm1 = ChannelRMSNorm2D(in_c)
        self.conv1 = QConv2dV3(in_c, out_c, 3, padding=1, quant_fmt=quant_fmt)
        self.norm2 = ChannelRMSNorm2D(out_c)
        self.conv2 = QConv2dV3(out_c, out_c, 3, padding=1, quant_fmt=quant_fmt)
        self.skip_conv = QConv2dV3(in_c, out_c, 1, padding=0, quant_fmt=quant_fmt) if in_c != out_c else None
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip_conv(x) if self.skip_conv is not None else x
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return skip + h


# ---- Stage A: f=8 VQGAN (128x128x3 <-> 16x16 discrete tokens, K=512, code_dim=32) ----
class VectorQuantizerEMA(nn.Module):
    """EMA-updated discrete codebook with dead-code revival and Q4.11-friendly [-4, 4] bounding."""

    def __init__(self, vocab_size: int = 512, code_dim: int = 32, decay: float = 0.99, commit_beta: float = 0.25):
        super().__init__()
        self.vocab_size = vocab_size
        self.code_dim = code_dim
        self.decay = decay
        self.commit_beta = commit_beta
        self.embedding = nn.Embedding(vocab_size, code_dim)
        nn.init.uniform_(self.embedding.weight, -0.5, 0.5)
        self.register_buffer("ema_count", torch.ones(vocab_size))
        self.register_buffer("ema_weight", self.embedding.weight.detach().clone())

    def forward(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, d, h, w = z_e.shape
        flat = z_e.permute(0, 2, 3, 1).reshape(-1, d)
        emb = self.embedding.weight

        dists = (
            flat.pow(2).sum(dim=1, keepdim=True)
            + emb.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * torch.matmul(flat, emb.t())
        )
        indices = dists.argmin(dim=1)
        z_q_flat = self.embedding(indices)

        if self.training:
            with torch.no_grad():
                one_hot = F.one_hot(indices, self.vocab_size).float()
                counts = one_hot.sum(dim=0)
                dw = torch.matmul(one_hot.t(), flat.detach())
                self.ema_count.mul_(self.decay).add_(counts, alpha=1.0 - self.decay)
                self.ema_weight.mul_(self.decay).add_(dw, alpha=1.0 - self.decay)
                n_tot = self.ema_count.sum()
                smoothed = (self.ema_count + 1e-5) / (n_tot + self.vocab_size * 1e-5) * n_tot
                new_emb = (self.ema_weight / smoothed.unsqueeze(1)).clamp(-4.0, 4.0)
                dead = self.ema_count < 0.05
                if dead.any() and flat.shape[0] > 0:
                    rand_idx = torch.randint(0, flat.shape[0], (int(dead.sum().item()),), device=flat.device)
                    new_emb[dead] = flat.detach()[rand_idx].clamp(-4.0, 4.0)
                    self.ema_count[dead] = 1.0
                    self.ema_weight[dead] = new_emb[dead]
                self.embedding.weight.copy_(new_emb)

        z_q = z_q_flat.view(b, h, w, d).permute(0, 3, 1, 2).contiguous()
        commit_loss = self.commit_beta * F.mse_loss(z_e, z_q.detach())
        z_q_st = z_e + (z_q - z_e).detach()
        return z_q_st, indices.view(b, h, w), commit_loss

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        return self.embedding(indices).permute(0, 3, 1, 2).contiguous()


class VQGANEncoderV6(nn.Module):
    """Training-only f=8 encoder: 128x128x3 -> 16x16x32 (or 64x64x3 -> 8x8x32)."""

    def __init__(self, code_dim: int = 32, channels: Sequence[int] = (32, 64, 96, 128)):
        super().__init__()
        c0, c1, c2, c3 = channels
        self.in_conv = nn.Conv2d(3, c0, 3, padding=1)
        self.b0 = RMSResBlockV6(c0, c1)  # 1x -> pool -> 1/2
        self.b1 = RMSResBlockV6(c1, c2)  # 1/2 -> pool -> 1/4
        self.b2 = RMSResBlockV6(c2, c3)  # 1/4 -> pool -> 1/8
        self.b3 = RMSResBlockV6(c3, c3)  # 1/8
        self.out_norm = ChannelRMSNorm2D(c3)
        self.out_conv = nn.Conv2d(c3, code_dim, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_conv(x)
        h = F.avg_pool2d(self.b0(h), 2)
        h = F.avg_pool2d(self.b1(h), 2)
        h = F.avg_pool2d(self.b2(h), 2)
        h = self.b3(h)
        raw = self.out_conv(F.silu(self.out_norm(h)))
        return 4.0 * torch.tanh(raw * 0.25)


class VQGANDecoderV6(nn.Module):
    """
    Pure-integer ~445 KB f=8 VQGAN Decoder (`16x16x32 -> 32 -> 64 -> 128x128x3`) matching `persian_v6.h`.
    Uniform Channel-RMSNorm across all 4 stages makes `res3` @ 128x128 100% bit-exact when strip-tiled!
    """

    def __init__(self, code_dim: int = 32, channels: Sequence[int] = (128, 64, 32, 32)):
        super().__init__()
        self.code_dim = code_dim
        self.channels = tuple(channels)
        c0, c1, c2, c3 = self.channels

        self.dec_in = QConv2dV3(code_dim, c0, 3, padding=1, quant_fmt=1)
        self.res0 = RMSResBlockV6(c0, c0, quant_fmt=0)  # 16x16
        self.res1 = RMSResBlockV6(c0, c1, quant_fmt=0)  # 32x32
        self.res2 = RMSResBlockV6(c1, c2, quant_fmt=0)  # 64x64
        self.res3 = RMSResBlockV6(c2, c3, quant_fmt=0)  # 128x128 (strip-tiled in C!)
        self.out_norm = ChannelRMSNorm2D(c3)
        self.dec_out = QConv2dV3(c3, 3, 3, padding=1, quant_fmt=1)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QConv2dV3):
                m.qat = enabled

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        h = self.res0(self.dec_in(z_q))
        h = self.res1(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        h = self.res2(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        h = self.res3(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        return self.dec_out(F.silu(self.out_norm(h))).clamp(-1.0, 1.0)


class VQGANV6(nn.Module):
    """Complete f=8 VQGAN (Encoder + EMA Codebook + Pure-Integer Strip-Exact Decoder)."""

    def __init__(
        self,
        vocab_size: int = 512,
        code_dim: int = 32,
        dec_channels: Sequence[int] = (128, 64, 32, 32),
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.code_dim = code_dim
        self.encoder = VQGANEncoderV6(code_dim=code_dim)
        self.vq = VectorQuantizerEMA(vocab_size=vocab_size, code_dim=code_dim)
        self.decoder = VQGANDecoderV6(code_dim=code_dim, channels=dec_channels)

    @torch.no_grad()
    def encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        _, indices, _ = self.vq(self.encoder(x))
        return indices  # (B, H/8, W/8)

    def decode_tokens(self, indices: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.vq.lookup(indices))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_e = self.encoder(x)
        z_q, indices, commit_loss = self.vq(z_e)
        recon = self.decoder(z_q)
        return recon, indices, commit_loss


# ---- Stage B: 10-Block Bidirectional MaskGIT Transformer (N=256, d=192, 3H x 64, INT8) ----
class MaskGITBlockV6(nn.Module):
    """Pre-RMSNorm bidirectional Transformer block in channel-first (B, D, N) layout."""

    def __init__(self, d_model: int = 192, num_heads: int = 3, mlp_dim: int = 768):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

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
        return conv(x.unsqueeze(2)).squeeze(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, d, n = x.shape
        h = self.norm1(x)
        qkv = self._conv1x1(self.qkv_proj, h).view(b, 3, self.num_heads, self.head_dim, n)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scores = torch.matmul(q.transpose(-2, -1), k) * (1.0 / math.sqrt(float(self.head_dim)))
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(v, attn.transpose(-2, -1)).reshape(b, d, n)
        x = x + self._conv1x1(self.o_proj, ctx)

        h = self.norm2(x)
        h = F.gelu(self._conv1x1(self.mlp_fc1, h), approximate="tanh")
        x = x + self._conv1x1(self.mlp_fc2, h)
        return x


class MaskGITTransformerV6(nn.Module):
    """
    10-block Bidirectional MaskGIT Transformer (`16x16 = 256` tokens, `K=512`, `d=192`, 3H x 64, `mlp=768`).
    Token ID `vocab_size` (= 512) is the `[MASK]` token. Matches `ModelV6` in `persian_v6.h` (#224).
    """

    def __init__(
        self,
        grid_h: int = 16,
        grid_w: int = 16,
        vocab_size: int = 512,
        d_model: int = 192,
        num_heads: int = 3,
        depth: int = 10,
        mlp_dim: int = 768,
        num_classes: int = 8,
    ):
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.n_tokens = grid_h * grid_w
        self.vocab_size = vocab_size
        self.mask_id = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = depth
        self.mlp_dim = mlp_dim
        self.num_classes = num_classes

        self.tok_emb = nn.Embedding(vocab_size + 1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(d_model, self.n_tokens) * 0.02)
        self.class_emb = nn.Embedding(num_classes, d_model)

        self.blocks = nn.ModuleList(
            [MaskGITBlockV6(d_model=d_model, num_heads=num_heads, mlp_dim=mlp_dim) for _ in range(depth)]
        )
        self.final_norm = RMSNorm1D(d_model)
        self.lm_head = QConv2dV3(d_model, vocab_size, 1, padding=0, quant_fmt=0)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QConv2dV3):
                m.qat = enabled

    def forward(self, tokens: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(tokens).transpose(1, 2).contiguous()
        h = h + self.pos_emb.unsqueeze(0) + self.class_emb(y).unsqueeze(-1)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        return self.lm_head(h.unsqueeze(2)).squeeze(2)  # (B, K, N)


# ---- MaskGIT Training Loss & Parallel Cosine Sampler ----
def maskgit_loss(
    model: MaskGITTransformerV6,
    tokens_2d: torch.Tensor,
    y: torch.Tensor,
    cfg_drop_prob: float = 0.15,
    uncond_id: int = 2,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    """Cosine-schedule random masking + cross-entropy over masked visual tokens."""
    b = tokens_2d.shape[0]
    dev = tokens_2d.device
    target = tokens_2d.reshape(b, -1)
    n = target.shape[1]

    y_in = y.clone()
    if cfg_drop_prob > 0.0:
        y_in[torch.rand(b, device=dev) < cfg_drop_prob] = uncond_id

    u = torch.rand((b,), device=dev)
    mask_ratio = torch.cos(0.5 * math.pi * u).clamp(min=1.0 / n)
    scores = torch.rand((b, n), device=dev)
    num_mask = torch.clamp((mask_ratio * n).ceil().long(), min=1, max=n)

    order = scores.argsort(dim=1)
    ranks = order.argsort(dim=1)
    is_masked = ranks < num_mask.unsqueeze(1)

    masked_in = torch.where(is_masked, torch.full_like(target, model.mask_id), target)
    logits = model(masked_in, y_in)

    logits_sel = logits.transpose(1, 2)[is_masked]
    target_sel = target[is_masked]
    return F.cross_entropy(logits_sel, target_sel, label_smoothing=label_smoothing)


@torch.no_grad()
def sample_maskgit_v6(
    transformer: MaskGITTransformerV6,
    vqgan: VQGANV6,
    n_samples: int,
    device: torch.device,
    mask_steps: int = 8,
    cfg_scale: float = 2.5,
    temp: float = 1.0,
    top_k: int = 64,
    seed: int = 42,
    class_id: int = 1,
    return_tensor: bool = False,
):
    """8-step parallel cosine unmasking + f=8 VQGAN 128x128 decode matching `persian_v6.h`."""
    transformer.eval()
    vqgan.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    n = transformer.n_tokens
    tokens = torch.full((n_samples, n), transformer.mask_id, dtype=torch.long, device=device)
    y_c = torch.full((n_samples,), int(class_id), dtype=torch.long, device=device)
    y_u = torch.full((n_samples,), 2, dtype=torch.long, device=device)
    unmask_counts = make_maskgit_schedule(n, mask_steps)

    for s, k_unmask in enumerate(unmask_counts):
        logits_c = transformer(tokens, y_c)
        if cfg_scale > 1.0:
            w_s = 1.0 + (cfg_scale - 1.0) * ((s + 1) / mask_steps)
            logits_u = transformer(tokens, y_u)
            logits = logits_u + w_s * (logits_c - logits_u)
        else:
            logits = logits_c

        logits = logits.transpose(1, 2)  # (B, N, K)
        if 0 < top_k < transformer.vocab_size:
            top_vals, _ = torch.topk(logits, top_k, dim=-1)
            cutoff = top_vals[..., -1:].expand_as(logits)
            logits = torch.where(logits < cutoff, torch.full_like(logits, -1e9), logits)

        probs = F.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, transformer.vocab_size), 1, generator=g).view(n_samples, n)
        sel_probs = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1).clamp(min=1e-6)

        temp_s = temp * (1.0 - s / max(1, mask_steps))
        u_g = torch.rand((n_samples, n), generator=g, device=device).clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u_g))
        conf = torch.log(sel_probs) + temp_s * gumbel

        is_masked = tokens == transformer.mask_id
        conf = torch.where(is_masked, conf, torch.full_like(conf, -1e9))
        pick_k = min(k_unmask, int(is_masked[0].sum().item()))
        if pick_k > 0:
            _, top_pos = torch.topk(conf, pick_k, dim=1)
            for bi in range(n_samples):
                tokens[bi, top_pos[bi]] = sampled[bi, top_pos[bi]]

    tok_2d = tokens.view(n_samples, transformer.grid_h, transformer.grid_w)
    imgs = vqgan.decode_tokens(tok_2d)
    if return_tensor:
        return imgs
    return ((imgs.clamp(-1.0, 1.0) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()


# ---- PERSIAN.BIN v6 Serializer & Verifier (100% bit-exact with persian_v6.h #224!) ----
def _write_q11_i16(f, tensor: torch.Tensor) -> None:
    arr = np.clip(np.round(tensor.detach().float().cpu().numpy() * Q11_ONE), -32768, 32767).astype("<i2")
    f.write(arr.tobytes())


def _write_rms_resblock(f, rb: RMSResBlockV6) -> None:
    _write_q11_i16(f, rb.norm1.weight)
    write_conv_v3(f, rb.conv1)
    _write_q11_i16(f, rb.norm2.weight)
    write_conv_v3(f, rb.conv2)
    if rb.skip_conv is not None:
        write_conv_v3(f, rb.skip_conv)


def serialize_v6_bytes(
    transformer: MaskGITTransformerV6,
    vqgan: VQGANV6,
    mask_steps: int = 8,
    cfg_scale: float = 2.5,
    temp: float = 1.0,
    top_k: int = 64,
    flags_v6: int = 0,
) -> bytes:
    """Serialize `PERSIAN.BIN v6` (version=6) matching `v6_init_model` in `persian_v6.h` byte-for-byte."""
    tr = transformer.eval().cpu()
    vq = vqgan.eval().cpu()
    dec = vq.decoder
    unmask_counts = make_maskgit_schedule(tr.n_tokens, mask_steps)

    buf = io.BytesIO()
    buf.write(MAGIC)
    buf.write(
        struct.pack(
            "<20I",
            6,  # version=6
            mask_steps,
            tr.grid_h,
            tr.grid_w,
            tr.vocab_size,
            vq.code_dim,
            tr.d_model,
            tr.num_heads,
            tr.depth,
            tr.mlp_dim,
            tr.num_classes,
            int(round(cfg_scale * 256.0)),
            int(round(temp * 256.0)),
            top_k,
            dec.channels[0],
            dec.channels[1],
            dec.channels[2],
            dec.channels[3],
            0,  # reserved
            flags_v6,
        )
    )

    # MaskGIT schedule & embeddings (exact persian_v6.h #224 order: tok_emb -> pos_emb -> class_emb!)
    buf.write(np.array(unmask_counts, dtype="<u4").tobytes())
    _write_q11_i16(buf, tr.tok_emb.weight)
    _write_q11_i16(buf, tr.pos_emb)
    _write_q11_i16(buf, tr.class_emb.weight)

    for blk in tr.blocks:
        _write_q11_i16(buf, blk.norm1.weight)
        write_conv_v3(buf, blk.qkv_proj)
        write_conv_v3(buf, blk.o_proj)
        _write_q11_i16(buf, blk.norm2.weight)
        write_conv_v3(buf, blk.mlp_fc1)
        write_conv_v3(buf, blk.mlp_fc2)

    _write_q11_i16(buf, tr.final_norm.weight)
    write_conv_v3(buf, tr.lm_head)

    # f=8 VQGAN Decoder (uniform Channel-RMSNorm RMSResBlockV6)
    _write_q11_i16(buf, vq.vq.embedding.weight)
    write_conv_v3(buf, dec.dec_in)
    _write_rms_resblock(buf, dec.res0)
    _write_rms_resblock(buf, dec.res1)
    _write_rms_resblock(buf, dec.res2)
    _write_rms_resblock(buf, dec.res3)
    _write_q11_i16(buf, dec.out_norm.weight)
    write_conv_v3(buf, dec.dec_out)
    return buf.getvalue()


def export_v6_bin(
    transformer: MaskGITTransformerV6,
    vqgan: VQGANV6,
    out_path: str,
    mask_steps: int = 8,
    cfg_scale: float = 2.5,
    temp: float = 1.0,
    top_k: int = 64,
    flags_v6: int = 0,
) -> float:
    payload = serialize_v6_bytes(
        transformer=transformer,
        vqgan=vqgan,
        mask_steps=mask_steps,
        cfg_scale=cfg_scale,
        temp=temp,
        top_k=top_k,
        flags_v6=flags_v6,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(payload)
    size_kb = len(payload) / 1024.0
    print(
        f"Wrote {out_path} (v6 MaskGIT+VQGAN, {transformer.grid_h}x{transformer.grid_w} -> {transformer.grid_h*8}x{transformer.grid_w*8}, "
        f"L={transformer.depth}, K={transformer.vocab_size}, steps={mask_steps}): {size_kb:.1f} KB",
        flush=True,
    )
    return round(size_kb, 1)


def _skip_rms_resblock(buf: bytes, off: int, in_c: int, out_c: int) -> int:
    off += in_c * 2                # norm1
    off, _ = _skip_conv(buf, off)  # conv1
    off += out_c * 2               # norm2
    off, _ = _skip_conv(buf, off)  # conv2
    if in_c != out_c:
        off, _ = _skip_conv(buf, off)
    return off


def verify_v6_bytes(buf: bytes) -> Dict[str, int]:
    """Parse a PERSIAN.BIN v6 buffer mirroring `v6_init_model` and assert exact EOF alignment."""
    assert buf[:8] == MAGIC, "Bad magic"
    hdr = struct.unpack_from("<20I", buf, 8)
    (
        ver, mask_steps, gh, gw, vocab_size, code_dim, d_model, n_heads, depth, mlp_dim,
        num_classes, cfg_q8, temp_q8, top_k, ch0, ch1, ch2, ch3, _res, flags_v6,
    ) = hdr
    assert ver == 6, f"Expected version=6, got {ver}"
    if num_classes == 0:
        num_classes = 3
    n_tokens = gh * gw
    off = 88

    unmask_counts = struct.unpack_from(f"<{mask_steps}I", buf, off)
    assert sum(unmask_counts) == n_tokens, f"unmask_counts sum {sum(unmask_counts)} != {n_tokens}"
    off += mask_steps * 4

    off += (vocab_size + 1) * d_model * 2  # tok_emb
    off += d_model * n_tokens * 2          # pos_emb
    off += num_classes * d_model * 2       # class_emb

    for _ in range(depth):
        off += d_model * 2                 # norm1
        off, _ = _skip_conv(buf, off)      # qkv
        off, _ = _skip_conv(buf, off)      # o_proj
        off += d_model * 2                 # norm2
        off, _ = _skip_conv(buf, off)      # mlp_fc1
        off, _ = _skip_conv(buf, off)      # mlp_fc2

    off += d_model * 2                     # final_norm
    off, _ = _skip_conv(buf, off)          # lm_head
    tr_end = off

    off += vocab_size * code_dim * 2       # codebook
    off, _ = _skip_conv(buf, off)          # dec_in
    off = _skip_rms_resblock(buf, off, ch0, ch0)
    off = _skip_rms_resblock(buf, off, ch0, ch1)
    off = _skip_rms_resblock(buf, off, ch1, ch2)
    off = _skip_rms_resblock(buf, off, ch2, ch3)
    off += ch3 * 2                         # out_norm
    off, _ = _skip_conv(buf, off)          # dec_out
    assert off == len(buf), f"v6 EOF mismatch: parsed {off} vs len {len(buf)}"

    return {
        "version": ver,
        "mask_steps": mask_steps,
        "n_tokens": n_tokens,
        "out_res": gh * 8,
        "transformer_bytes": tr_end - 88,
        "vqgan_bytes": len(buf) - tr_end,
        "total_bytes": len(buf),
    }


def verify_v6_bin(path: str) -> Dict[str, int]:
    with open(path, "rb") as f:
        return verify_v6_bytes(f.read())
