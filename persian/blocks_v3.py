"""
PERSIAN386 v3 Modular Building Blocks (`persian/blocks_v3.py`).

100% bit-aligned with `persian_v3.h` and `train_v20.py`:
  - STE quantization helpers: NF4-blk36, INT8 per-channel, INT16 per-channel, Q4.11 activations
  - QConv2dV3: universal quantized 1x1 / 3x3 conv (fmt=0 INT8, fmt=1 INT16, fmt=2 NF4-blk36)
  - ADMResBlockV3: GroupNorm + SiLU + AdaGN(scale, shift) + unclamped skip highway
  - MHSAV3: 4-head multi-head self-attention (d_attn=128 = 4x32)
  - ADMUNetV3: Native 64x64 Space-to-Depth (32x32x12) ADM-U-Net with multi-class coat conditioning
  - LateESRGAN128: Pure-integer 64x64 -> 128x128 Late-PixelShuffle ESRGAN (flags_v3 & 1)
  - Stage2StreamESR128: Heavy disk-streamed 64x64 -> 128x128 refiner (flags_v3 & 4)
  - Rectified Flow shifted schedule + Euler / AB2 / Heun sampler (CFG + Autoguidance)
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC = b"PCAT386\x00"
Q11_ONE = 2048.0

# Coat-color conditioning class IDs (matches persian_v3.h / persian_wasm.c)
COAT_CLASSES = {
    "general_cat": 0,
    "persian": 1,
    "uncond": 2,
    "white": 3,
    "ginger": 4,
    "silver": 5,
    "black": 6,
    "calico": 7,
}

# Exact QLoRA NF4 codebook matching V3_NF4_Q12 in persian_v3.h
NF4_Q12_NP = np.array(
    [
        -4096, -2852, -2151, -1617, -1165, -757, -373, 0,
        326, 659, 1008, 1384, 1805, 2305, 2961, 4096,
    ],
    dtype=np.float32,
)
NF4_FLOAT_NP = NF4_Q12_NP / 4096.0


# ---- Time Embedding & Schedule ----
def sinusoidal_t_emb(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """t in [0, 1] -> sinusoidal embedding scaled by 1000.0 (stored as int16 Q4.11 in PERSIAN.BIN v3/v4)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = (t.float() * 1000.0).unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def make_shifted_rf_schedule(steps: int, shift: float = 2.0) -> np.ndarray:
    """SD3 resolution-shifted Rectified Flow schedule t in [1 -> 0]: t' = s*t / (1 + (s-1)*t)."""
    u = np.linspace(1.0, 0.0, steps + 1, dtype=np.float64)
    t = (shift * u) / (1.0 + (shift - 1.0) * u)
    t[0] = 1.0
    t[-1] = 0.0
    return t


# ---- Straight-Through Estimator (STE) Quantization Helpers ----
def fake_quant_nf4_blk36(w: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """STE simulation of NF4-blk36 (4 in_c x 3x3 = 36 weights per block) with uint8 block scales."""
    oc, ic, kh, kw = w.shape
    n_blk = ic // 4
    wb = w.view(oc, n_blk, 36)
    ch_max = wb.detach().abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
    blk_max = wb.detach().abs().amax(dim=2, keepdim=True)
    bs_u8 = torch.clamp(torch.round(255.0 * blk_max / ch_max), 0.0, 255.0)
    eff_scale = (ch_max * (bs_u8 / 255.0)).clamp(min=1e-7)
    norm_w = (wb / eff_scale).clamp(-1.0, 1.0)
    idx = (norm_w.unsqueeze(-1) - codebook).abs().argmin(dim=-1)
    q_wb = codebook[idx] * eff_scale
    q_w = q_wb.view(oc, ic, kh, kw)
    return w + (q_w - w).detach()


def fake_quant_int8_pc(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric INT8 STE ([-127, 127])."""
    dims = tuple(range(1, w.ndim))
    w_max = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-6)
    scale = w_max / 127.0
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (w_q - w).detach()


def fake_quant_int16_pc(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric INT16 STE ([-32767, 32767])."""
    dims = tuple(range(1, w.ndim))
    w_max = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-6)
    scale = w_max / 32767.0
    w_q = torch.clamp(torch.round(w / scale), -32767.0, 32767.0) * scale
    return w + (w_q - w).detach()


def fake_quant_q411(x: torch.Tensor) -> torch.Tensor:
    """Q4.11 fixed-point activation/bias STE (1.0 = 2048, range [-16.0, +15.9995])."""
    x_q = torch.clamp(torch.round(x * Q11_ONE), -32768.0, 32767.0) / Q11_ONE
    return x + (x_q - x).detach()


# ---- Universal Quantized Conv & ADM Blocks ----
class QConv2dV3(nn.Conv2d):
    """Conv2d matching ConvV3 in persian_v3.h (fmt: 0=INT8, 1=INT16, 2=NF4-blk36)."""

    def __init__(self, in_c: int, out_c: int, k: int, padding: int = 0, quant_fmt: int = 0):
        super().__init__(in_c, out_c, k, padding=padding, bias=True)
        self.quant_fmt = quant_fmt
        self.qat = False
        self.qat_bias = False

    def forward(self, x: torch.Tensor, codebook: Optional[torch.Tensor] = None) -> torch.Tensor:
        w = self.weight
        b = self.bias
        if self.qat:
            if self.quant_fmt == 2 and codebook is not None:
                w = fake_quant_nf4_blk36(w, codebook)
            elif self.quant_fmt == 1:
                w = fake_quant_int16_pc(w)
            elif self.quant_fmt == 0:
                w = fake_quant_int8_pc(w)
            if self.qat_bias and b is not None:
                b = fake_quant_q411(b)
        return F.conv2d(x, w, b, padding=self.padding)


class ADMResBlockV3(nn.Module):
    """ADM ResBlock: GroupNorm + SiLU + Conv1 + GroupNorm + AdaGN(scale, shift) + SiLU + Conv2 + Skip."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        gn_groups: int = 16,
        t_dim: int = 128,
        use_nf4: bool = False,
    ):
        super().__init__()
        self.gn1 = nn.GroupNorm(gn_groups, in_c, eps=1e-5)
        fmt1 = 2 if (use_nf4 and in_c % 4 == 0) else 0
        fmt2 = 2 if (use_nf4 and out_c % 4 == 0) else 0
        self.conv1 = QConv2dV3(in_c, out_c, 3, padding=1, quant_fmt=fmt1)
        self.gn2 = nn.GroupNorm(gn_groups, out_c, eps=1e-5)
        self.ada_proj = QConv2dV3(t_dim, 2 * out_c, 1, padding=0, quant_fmt=0)
        self.conv2 = QConv2dV3(out_c, out_c, 3, padding=1, quant_fmt=fmt2)
        self.skip_conv = QConv2dV3(in_c, out_c, 1, padding=0, quant_fmt=0) if in_c != out_c else None

        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(
        self, x: torch.Tensor, t_silu: torch.Tensor, codebook: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        skip = self.skip_conv(x, codebook) if self.skip_conv is not None else x
        h = self.conv1(F.silu(self.gn1(x)), codebook)
        h = self.gn2(h)
        ada = self.ada_proj(t_silu.unsqueeze(-1).unsqueeze(-1), codebook)
        scale, shift = ada.chunk(2, dim=1)
        h = F.silu((1.0 + scale) * h + shift)
        h = self.conv2(h, codebook)
        return skip + h


class MHSAV3(nn.Module):
    """4-Head MHSA (d_attn=128 = 4x32) matching v3_mhsa_inplace in persian_v3.h."""

    def __init__(self, c: int, gn_groups: int = 16):
        super().__init__()
        self.pre_gn = nn.GroupNorm(gn_groups, c, eps=1e-5)
        self.qkv_proj = QConv2dV3(c, 384, 1, padding=0, quant_fmt=0)
        self.o_proj = QConv2dV3(128, c, 1, padding=0, quant_fmt=0)
        nn.init.zeros_(self.o_proj.weight)
        nn.init.zeros_(self.o_proj.bias)

    def forward(self, x: torch.Tensor, codebook: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv_proj(self.pre_gn(x), codebook).view(b, 3, 4, 32, n)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scores = torch.matmul(q.transpose(-2, -1), k) * (1.0 / math.sqrt(32.0))
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(v, attn.transpose(-2, -1)).reshape(b, 128, h, w)
        return x + self.o_proj(ctx, codebook)


class ADMUNetV3(nn.Module):
    """Native 64x64 Space-to-Depth (32x32x12) ADM-U-Net matching ModelV3 in persian_v3.h."""

    def __init__(
        self,
        in_ch: int = 12,
        channels: Sequence[int] = (64, 128, 192, 320),
        num_res: int = 2,
        gn_groups: int = 16,
        attn_mask: int = 0b1100,
        num_classes: int = 3,
        use_nf4_deep: bool = True,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.channels = tuple(channels)
        self.num_res = num_res
        self.gn_groups = gn_groups
        self.attn_mask = attn_mask
        self.num_classes = num_classes
        self.register_buffer("nf4_codebook", torch.from_numpy(NF4_FLOAT_NP))

        self.t_fc1 = QConv2dV3(64, 128, 1, padding=0, quant_fmt=0)
        self.t_fc2 = QConv2dV3(128, 128, 1, padding=0, quant_fmt=0)
        self.class_emb = nn.Embedding(num_classes, 128)

        self.in_conv = QConv2dV3(in_ch, self.channels[0], 3, padding=1, quant_fmt=1)

        self.enc_res = nn.ModuleList()
        self.enc_attn = nn.ModuleList()
        for lvl in range(3):
            blocks = nn.ModuleList()
            use_nf4 = use_nf4_deep and (lvl >= 1)
            for r in range(num_res):
                ic = self.channels[lvl - 1] if (r == 0 and lvl > 0) else self.channels[lvl]
                blocks.append(ADMResBlockV3(ic, self.channels[lvl], gn_groups, 128, use_nf4=use_nf4))
            self.enc_res.append(blocks)
            self.enc_attn.append(
                MHSAV3(self.channels[lvl], gn_groups) if (attn_mask & (1 << lvl)) else nn.Identity()
            )

        self.bot_res0 = ADMResBlockV3(self.channels[2], self.channels[3], gn_groups, 128, use_nf4=use_nf4_deep)
        self.bot_attn = MHSAV3(self.channels[3], gn_groups) if (attn_mask & (1 << 3)) else nn.Identity()
        self.bot_res1 = ADMResBlockV3(self.channels[3], self.channels[3], gn_groups, 128, use_nf4=use_nf4_deep)

        self.dec_res = nn.ModuleList()
        self.dec_attn = nn.ModuleList()
        for lvl in range(3):
            blocks = nn.ModuleList()
            use_nf4 = use_nf4_deep and (lvl >= 1)
            for r in range(num_res):
                ic = (self.channels[lvl + 1] + self.channels[lvl]) if r == 0 else self.channels[lvl]
                blocks.append(ADMResBlockV3(ic, self.channels[lvl], gn_groups, 128, use_nf4=use_nf4))
            self.dec_res.append(blocks)
            self.dec_attn.append(
                MHSAV3(self.channels[lvl], gn_groups) if (attn_mask & (1 << lvl)) else nn.Identity()
            )

        self.out_gn = nn.GroupNorm(gn_groups, self.channels[0], eps=1e-5)
        self.out_conv = QConv2dV3(self.channels[0], in_ch, 3, padding=1, quant_fmt=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QConv2dV3):
                m.qat = enabled

    def expand_classes(self, new_num_classes: int) -> None:
        """Expand class_emb from 3 -> N (initializing new coat embeddings from class 1 = Persian)."""
        if new_num_classes <= self.num_classes:
            return
        old_w = self.class_emb.weight.detach().clone()
        new_emb = nn.Embedding(new_num_classes, 128, device=old_w.device, dtype=old_w.dtype)
        with torch.no_grad():
            new_emb.weight[: self.num_classes].copy_(old_w)
            for cid in range(self.num_classes, new_num_classes):
                new_emb.weight[cid].copy_(old_w[1] + 0.02 * torch.randn_like(old_w[1]))
        self.class_emb = new_emb
        self.num_classes = new_num_classes

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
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


# ---- 128x128 Late-PixelShuffle ESRGAN (flags_v3 & 1 and flags_v3 & 4) ----
class LateESRGAN128(nn.Module):
    """
    Exact bit-aligned 64x64 -> 128x128 Late-PixelShuffle ESRGAN (`flags_v3 & 1`).
    Matches `v3_decode_output` in `persian_v3.h:867-882`:
      esr128[0]: Conv3x3(3 -> 32)  + ReLU6
      esr128[1..3]: 3x Conv3x3(32 -> 32) + res*0.25 (>>2) + ReLU6
      esr128[4]: Conv3x3(32 -> 12) -> PixelShuffle(2) + Bilinear2x(img64), clamp [-1, 1]
    Weight footprint: ~32 KB in INT8 (zero extra 386 RAM!).
    """

    def __init__(self, c: int = 32, n_res: int = 3, quant_fmt: int = 0):
        super().__init__()
        self.c = c
        self.n_res = n_res
        self.in_conv = QConv2dV3(3, c, 3, padding=1, quant_fmt=quant_fmt)
        self.res_convs = nn.ModuleList([QConv2dV3(c, c, 3, padding=1, quant_fmt=quant_fmt) for _ in range(n_res)])
        self.up_conv = QConv2dV3(c, 12, 3, padding=1, quant_fmt=quant_fmt)
        self.qat = False

        for conv in self.res_convs:
            nn.init.kaiming_normal_(conv.weight, a=0.0, nonlinearity="relu")
            conv.weight.data.mul_(0.5)
            nn.init.zeros_(conv.bias)
        nn.init.zeros_(self.up_conv.weight)
        nn.init.zeros_(self.up_conv.bias)

    def conv_list(self):
        """Ordered list of ConvV3 layers matching `m->esr128[0..4]` in persian_v3.h."""
        return [self.in_conv, *list(self.res_convs), self.up_conv]

    def set_qat(self, enabled: bool) -> None:
        self.qat = enabled
        for conv in self.conv_list():
            conv.qat = enabled
            conv.qat_bias = enabled

    def forward(self, x64: torch.Tensor) -> torch.Tensor:
        if self.qat:
            x64 = fake_quant_q411(x64)
        h = F.relu6(self.in_conv(x64))
        if self.qat:
            h = fake_quant_q411(h)
        for conv in self.res_convs:
            h = F.relu6(conv(h) * 0.25 + h)
            if self.qat:
                h = fake_quant_q411(h)
        delta_12 = self.up_conv(h)
        delta_128 = F.pixel_shuffle(delta_12, 2)
        base_128 = F.interpolate(x64, scale_factor=2, mode="bilinear", align_corners=False)
        return (base_128 + delta_128).clamp(-1.0, 1.0)


class Stage2StreamESR128(LateESRGAN128):
    """
    Heavy Phase-Level Disk-Streamed 64x64 -> 128x128 Refiner (`flags_v3 & 4`).
    Because PERSIAN.EXE frees Stage-1 U-Net weights before loading Stage-2 from disk,
    we can afford 64ch x 8 residual layers (~296 KB INT8) at zero peak-RAM increase!
    """

    def __init__(self, c: int = 64, n_res: int = 8, quant_fmt: int = 0):
        super().__init__(c=c, n_res=n_res, quant_fmt=quant_fmt)


# ---- Sampling & Helpers ----
@torch.no_grad()
def sample_rf_v3(
    model: ADMUNetV3,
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
    bad_model: Optional[ADMUNetV3] = None,
    esr128: Optional[LateESRGAN128] = None,
    return_tensor: bool = False,
):
    """
    Rectified Flow sampler matching persian_v3.h.
    - Supports Euler / AB2 / Heun solvers
    - Supports CFG (uncond class=2) OR Karras Autoguidance (`bad_model` replaces uncond!)
    - Optional `esr128` upscales native 64x64 -> 128x128
    """
    model.eval()
    if bad_model is not None:
        bad_model.eval()
    if esr128 is not None:
        esr128.eval()

    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n_samples, model.in_ch, 32, 32), generator=g, device=device)
    y_c = torch.full((n_samples,), int(class_id), device=device, dtype=torch.long)
    y_u = torch.full((n_samples,), 2, device=device, dtype=torch.long)
    ts = make_shifted_rf_schedule(steps, shift=shift)

    def eval_v(x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        t_t = torch.full((n_samples,), float(t_val), device=device, dtype=torch.float32)
        if cfg_scale > 1.0 and cfg_tmin <= t_val <= cfg_tmax:
            vc = model(x_cur, t_t, y_c)
            vu = bad_model(x_cur, t_t, y_c) if bad_model is not None else model(x_cur, t_t, y_u)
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

    img = F.pixel_shuffle(x, 2) if model.in_ch == 12 else x
    img = img.clamp(-1.0, 1.0)
    if esr128 is not None:
        img = esr128(img)
    if return_tensor:
        return img
    return ((img.clamp(-1.0, 1.0) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()


def augment_canonical(x: torch.Tensor) -> torch.Tensor:
    """Canonical eye-nose aligned augmentation: hflip + mild color jitter ONLY (no translation jitter)."""
    b = x.shape[0]
    flip = torch.rand((b, 1, 1, 1), device=x.device) < 0.5
    out = torch.where(flip, torch.flip(x, dims=[3]), x)
    scale = 1.0 + (torch.rand((b, 1, 1, 1), device=x.device) * 0.08 - 0.04)
    shift = torch.rand((b, 1, 1, 1), device=x.device) * 0.06 - 0.03
    return (out * scale + shift).clamp(-1.0, 1.0)


def save_grid(imgs: np.ndarray, path: str, cols: int = 4, scale: int = 1) -> None:
    """Save (N, H, W, 3) uint8 images into a clean PNG grid."""
    n, h, w, _ = imgs.shape
    rows = (n + cols - 1) // cols
    grid = Image.new("RGB", (cols * w, rows * h))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        grid.paste(Image.fromarray(im), (c * w, r * h))
    if scale != 1:
        grid = grid.resize((cols * w * scale, rows * h * scale), Image.Resampling.NEAREST)
    grid.save(path)


def load_v20_checkpoint(ckpt_path: str, device: torch.device) -> ADMUNetV3:
    """Load a v20/v22/v23 ADMUNetV3 PyTorch checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    channels = tuple(ckpt.get("channels", (64, 128, 192, 320))) if isinstance(ckpt, dict) else (64, 128, 192, 320)
    num_res = int(ckpt.get("num_res", 2)) if isinstance(ckpt, dict) else 2
    gn_groups = int(ckpt.get("gn_groups", 16)) if isinstance(ckpt, dict) else 16
    attn_mask = int(ckpt.get("attn_mask", 0b1100)) if isinstance(ckpt, dict) else 0b1100
    num_classes = int(sd["class_emb.weight"].shape[0])
    model = ADMUNetV3(
        in_ch=12,
        channels=channels,
        num_res=num_res,
        gn_groups=gn_groups,
        attn_mask=attn_mask,
        num_classes=num_classes,
    ).to(device)
    model.load_state_dict(sd)
    return model
