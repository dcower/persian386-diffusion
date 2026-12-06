"""
PERSIAN.BIN v3 Serializer & Verifier (`persian/export_v3.py`).

100% byte-for-byte compatible with `persian_v3.h` (v20) and locked #188 extensions:
  - Header[15] (`num_classes`): 0 => legacy 3 classes (v20/v21 bit-exact); >0 => N coat classes (e.g. 8)
  - flags_v3 bit 0 (1): Inline `LateESRGAN128` (`esr128[5]`: 3->32, 3x 32->32 res>>2, 32->12)
  - flags_v3 bit 1 (2): Autoguidance companion bad-model (appended after esr128/out_conv):
      `uint32 bad_len` + complete nested `PERSIAN.BIN v3` blob (parsed directly by `v3_init_model()`!)
  - flags_v3 bit 2 (4): Phase-Level Disk-Streamed Stage-2 Refiner:
      Right after the 72-byte v3 header: `uint32 stage1_bytes, stage2_bytes`.
      At offset `stage1_bytes`: `uint32 n_res, c_sr` + `in_conv(3->c_sr)` + `n_res` scaled-res
      `c_sr->c_sr` + `up_conv(c_sr->12)` -> PixelShuffle 2x + Bilinear 2x -> 128x128!
"""
from __future__ import annotations

import io
import os
import struct
from typing import BinaryIO, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .blocks_v3 import (
    ADMResBlockV3,
    ADMUNetV3,
    LateESRGAN128,
    MAGIC,
    MHSAV3,
    NF4_FLOAT_NP,
    Q11_ONE,
    QConv2dV3,
    Stage2StreamESR128,
    make_shifted_rf_schedule,
    sinusoidal_t_emb,
)


def write_gn_v3(f: BinaryIO, gn: nn.GroupNorm) -> None:
    gamma = np.clip(np.round(gn.weight.detach().float().cpu().numpy() * Q11_ONE), -32768, 32767).astype("<i2")
    beta = np.clip(np.round(gn.bias.detach().float().cpu().numpy() * Q11_ONE), -32768, 32767).astype("<i2")
    f.write(gamma.tobytes())
    f.write(beta.tobytes())


def write_conv_v3(f: BinaryIO, conv: QConv2dV3) -> None:
    w = conv.weight.detach().float().cpu().numpy()
    b = conv.bias.detach().float().cpu().numpy()
    out_c, in_c, kh, kw = w.shape
    fmt = int(conv.quant_fmt)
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
    elif fmt == 2:  # NF4-blk36 (exact match to persian_v3.h:447-462)
        assert kh == 3 and kw == 3 and (in_c % 4 == 0), f"NF4-blk36 requires 3x3 and in_c%4==0, got {w.shape}"
        n_blk = in_c // 4
        scale_q24 = np.zeros((out_c,), dtype="<i4")
        blk_scale = np.zeros((out_c, n_blk), dtype=np.uint8)
        nibbles = np.zeros((out_c, n_blk, 18), dtype=np.uint8)
        for oc in range(out_c):
            wb = w[oc].reshape(n_blk, 36)
            ch_max = max(float(np.max(np.abs(wb))), 1e-8)
            scale_q24[oc] = int(round((ch_max / 255.0) * (1 << 24)))
            for bi in range(n_blk):
                bmax = float(np.max(np.abs(wb[bi])))
                bs = int(np.clip(round(255.0 * bmax / ch_max), 0, 255))
                blk_scale[oc, bi] = bs
                if bs == 0:
                    idxs = np.full((36,), 7, dtype=np.uint8)
                else:
                    eff = ch_max * (bs / 255.0)
                    nw = np.clip(wb[bi] / eff, -1.0, 1.0)
                    idxs = np.argmin(np.abs(nw[:, None] - NF4_FLOAT_NP[None, :]), axis=1).astype(np.uint8)
                nibbles[oc, bi] = (idxs[0::2] & 0x0F) | ((idxs[1::2] & 0x0F) << 4)
        f.write(scale_q24.tobytes())
        f.write(blk_scale.tobytes())
        f.write(nibbles.tobytes())
    else:
        raise ValueError(f"Unknown ConvV3 quant_fmt={fmt}")

    bias_q11 = np.round(b * Q11_ONE).astype("<i4")
    f.write(bias_q11.tobytes())


def write_resblock_v3(f: BinaryIO, rb: ADMResBlockV3) -> None:
    write_gn_v3(f, rb.gn1)
    write_conv_v3(f, rb.conv1)
    write_gn_v3(f, rb.gn2)
    write_conv_v3(f, rb.ada_proj)
    write_conv_v3(f, rb.conv2)
    if rb.skip_conv is not None:
        write_conv_v3(f, rb.skip_conv)


def write_mhsa_v3(f: BinaryIO, mh: MHSAV3) -> None:
    write_gn_v3(f, mh.pre_gn)
    write_conv_v3(f, mh.qkv_proj)
    write_conv_v3(f, mh.o_proj)


def _serialize_v3_core_body(f: BinaryIO, model: ADMUNetV3, rf_steps: int, shift: float) -> None:
    ts = make_shifted_rf_schedule(rf_steps, shift=shift)
    t_q16 = np.clip(np.round(ts * 65536.0), 0, 65536).astype("<u4")
    t_sin = sinusoidal_t_emb(torch.from_numpy(ts.astype(np.float32)), 64).numpy()
    t_sin_q11 = np.clip(np.round(t_sin * Q11_ONE), -32768, 32767).astype("<i2")

    f.write(t_q16.tobytes())
    f.write(t_sin_q11.tobytes())
    write_conv_v3(f, model.t_fc1)
    write_conv_v3(f, model.t_fc2)
    cemb_q11 = np.clip(
        np.round(model.class_emb.weight.detach().float().cpu().numpy() * Q11_ONE), -32768, 32767
    ).astype("<i2")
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


def serialize_v3_bytes(
    model: ADMUNetV3,
    rf_steps: int = 25,
    shift: float = 2.0,
    solver: int = 2,
    cfg_scale: float = 2.5,
    cfg_tmin: float = 0.15,
    cfg_tmax: float = 0.85,
    esr128: Optional[LateESRGAN128 | Sequence[QConv2dV3]] = None,
    bad_model: Optional[ADMUNetV3] = None,
    stage2_stream: Optional[Stage2StreamESR128] = None,
) -> bytes:
    """Serialize a PERSIAN.BIN v3 payload to bytes (matching persian_v3.h + #188 byte-for-byte)."""
    model_cpu = model.eval().cpu()
    flags_v3 = 0
    if esr128 is not None:
        flags_v3 |= 1
    if bad_model is not None:
        flags_v3 |= 2
    if stage2_stream is not None:
        flags_v3 |= 4

    num_classes_hdr = 0 if model_cpu.num_classes == 3 else int(model_cpu.num_classes)

    header_bytes = MAGIC + struct.pack(
        "<16I",
        3,
        rf_steps,
        solver,
        model_cpu.in_ch,
        model_cpu.channels[0],
        model_cpu.channels[1],
        model_cpu.channels[2],
        model_cpu.channels[3],
        model_cpu.num_res,
        model_cpu.gn_groups,
        model_cpu.attn_mask,
        int(round(cfg_scale * 256.0)),
        int(round(cfg_tmin * 65536.0)),
        int(round(cfg_tmax * 65536.0)),
        flags_v3,
        num_classes_hdr,
    )

    body = io.BytesIO()
    _serialize_v3_core_body(body, model_cpu, rf_steps=rf_steps, shift=shift)

    if esr128 is not None:
        convs = esr128.conv_list() if isinstance(esr128, LateESRGAN128) else list(esr128)
        assert len(convs) == 5, f"Inline flags_v3&1 esr128 requires 5 ConvV3 layers, got {len(convs)}"
        for blk in convs:
            write_conv_v3(body, blk)

    if bad_model is not None:
        bad_bytes = serialize_v3_bytes(
            bad_model,
            rf_steps=rf_steps,
            shift=shift,
            solver=solver,
            cfg_scale=1.0,
            cfg_tmin=0.0,
            cfg_tmax=0.0,
        )
        body.write(struct.pack("<I", len(bad_bytes)))
        body.write(bad_bytes)

    stage1_body = body.getvalue()

    if stage2_stream is None:
        return header_bytes + stage1_body

    # flags_v3 & 4: insert <stage1_bytes, stage2_bytes> right after 72B header!
    s2 = io.BytesIO()
    stage2_cpu = stage2_stream.eval().cpu()
    s2.write(struct.pack("<II", stage2_cpu.n_res, stage2_cpu.c))
    for blk in stage2_cpu.conv_list():
        write_conv_v3(s2, blk)
    stage2_payload = s2.getvalue()

    stage1_bytes = len(header_bytes) + 8 + len(stage1_body)
    stage2_bytes = len(stage2_payload)
    return header_bytes + struct.pack("<II", stage1_bytes, stage2_bytes) + stage1_body + stage2_payload


def export_v3_bin(
    model: ADMUNetV3,
    out_path: str,
    rf_steps: int = 25,
    shift: float = 2.0,
    solver: int = 2,
    cfg_scale: float = 2.5,
    cfg_tmin: float = 0.15,
    cfg_tmax: float = 0.85,
    esr128: Optional[LateESRGAN128 | Sequence[QConv2dV3]] = None,
    bad_model: Optional[ADMUNetV3] = None,
    stage2_stream: Optional[Stage2StreamESR128] = None,
) -> float:
    """Export PERSIAN.BIN v3 to disk and return file size in KB."""
    payload = serialize_v3_bytes(
        model=model,
        rf_steps=rf_steps,
        shift=shift,
        solver=solver,
        cfg_scale=cfg_scale,
        cfg_tmin=cfg_tmin,
        cfg_tmax=cfg_tmax,
        esr128=esr128,
        bad_model=bad_model,
        stage2_stream=stage2_stream,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(payload)
    size_kb = len(payload) / 1024.0
    flags_v3 = (
        (1 if esr128 is not None else 0)
        | (2 if bad_model is not None else 0)
        | (4 if stage2_stream is not None else 0)
    )
    print(
        f"Wrote {out_path} (v3, steps={rf_steps}, solver={solver}, cfg={cfg_scale:.2f}, "
        f"classes={model.num_classes}, flags_v3={flags_v3}): {size_kb:.1f} KB",
        flush=True,
    )
    return round(size_kb, 1)


# ---- Pure-Python Binary Verifier (mirrors v3_init_model in persian_v3.h) ----
def _skip_gn(buf: bytes, off: int, c: int) -> int:
    nxt = off + c * 4
    assert nxt <= len(buf), f"GN truncated at {off}"
    return nxt


def _skip_conv(buf: bytes, off: int) -> Tuple[int, Tuple[int, int, int, int]]:
    in_c, out_c, k, fmt = struct.unpack_from("<IIII", buf, off)
    off += 16
    off += out_c * 4  # scale_q24
    if fmt == 0:
        off += out_c * in_c * k * k
    elif fmt == 1:
        off += out_c * in_c * k * k * 2
    elif fmt == 2:
        assert k == 3 and (in_c % 4 == 0)
        n_blk = out_c * (in_c // 4)
        off += n_blk + n_blk * 18
    else:
        raise ValueError(f"Bad ConvV3 fmt={fmt} at {off}")
    off += out_c * 4  # bias_q11
    assert off <= len(buf), f"ConvV3 truncated at {off}"
    return off, (in_c, out_c, k, fmt)


def _skip_resblock(buf: bytes, off: int, in_c: int, out_c: int) -> int:
    off = _skip_gn(buf, off, in_c)
    off, _ = _skip_conv(buf, off)
    off = _skip_gn(buf, off, out_c)
    off, _ = _skip_conv(buf, off)
    off, _ = _skip_conv(buf, off)
    if in_c != out_c:
        off, _ = _skip_conv(buf, off)
    return off


def _skip_mhsa(buf: bytes, off: int, c: int) -> int:
    off = _skip_gn(buf, off, c)
    off, _ = _skip_conv(buf, off)
    off, _ = _skip_conv(buf, off)
    return off


def verify_v3_bytes(buf: bytes) -> Dict[str, int]:
    """Parse a PERSIAN.BIN v3 buffer end-to-end and assert exact byte-count EOF alignment."""
    assert buf[:8] == MAGIC, "Bad magic"
    hdr = struct.unpack_from("<16I", buf, 8)
    (
        ver, rf_steps, solver, in_ch, c0, c1, c2, c3,
        num_res, gn_groups, attn_mask, cfg_q8, tmin_q16, tmax_q16, flags_v3, num_classes_hdr,
    ) = hdr
    assert ver == 3, f"Expected version=3, got {ver}"
    ch = (c0, c1, c2, c3)
    num_classes = 3 if num_classes_hdr == 0 else num_classes_hdr
    off = 72

    stage1_bytes = len(buf)
    stage2_bytes = 0
    if flags_v3 & 4:
        stage1_bytes, stage2_bytes = struct.unpack_from("<II", buf, off)
        off += 8
        assert stage1_bytes + stage2_bytes == len(buf), (
            f"Stream sizes mismatch: {stage1_bytes}+{stage2_bytes}!={len(buf)}"
        )

    t_cnt = rf_steps + 1
    off += t_cnt * 4 + t_cnt * 64 * 2
    off, _ = _skip_conv(buf, off)  # t_fc1
    off, _ = _skip_conv(buf, off)  # t_fc2
    off += num_classes * 128 * 2   # class_emb
    off, _ = _skip_conv(buf, off)  # in_conv

    for lvl in range(3):
        for r in range(num_res):
            ic = ch[lvl - 1] if (r == 0 and lvl > 0) else ch[lvl]
            off = _skip_resblock(buf, off, ic, ch[lvl])
        if attn_mask & (1 << lvl):
            off = _skip_mhsa(buf, off, ch[lvl])

    off = _skip_resblock(buf, off, ch[2], ch[3])
    if attn_mask & (1 << 3):
        off = _skip_mhsa(buf, off, ch[3])
    off = _skip_resblock(buf, off, ch[3], ch[3])

    for lvl in range(2, -1, -1):
        for r in range(num_res):
            ic = (ch[lvl + 1] + ch[lvl]) if r == 0 else ch[lvl]
            off = _skip_resblock(buf, off, ic, ch[lvl])
        if attn_mask & (1 << lvl):
            off = _skip_mhsa(buf, off, ch[lvl])

    off = _skip_gn(buf, off, ch[0])
    off, _ = _skip_conv(buf, off)

    bad_bytes = 0
    if flags_v3 & 1:
        for _ in range(5):
            off, _ = _skip_conv(buf, off)

    if flags_v3 & 2:
        (bad_len,) = struct.unpack_from("<I", buf, off)
        off += 4
        verify_v3_bytes(buf[off : off + bad_len])
        off += bad_len
        bad_bytes = 4 + bad_len

    assert off == stage1_bytes, f"Stage-1 EOF mismatch: parsed {off} vs expected {stage1_bytes}"

    if flags_v3 & 4:
        n_res_sr, c_sr = struct.unpack_from("<II", buf, off)
        off += 8
        for _ in range(n_res_sr + 2):
            off, _ = _skip_conv(buf, off)
        assert off == len(buf), f"Stage-2 EOF mismatch: parsed {off} vs file {len(buf)}"

    return {
        "version": ver,
        "rf_steps": rf_steps,
        "flags_v3": flags_v3,
        "num_classes": num_classes,
        "total_bytes": len(buf),
        "stage1_bytes": stage1_bytes,
        "bad_model_bytes": bad_bytes,
        "stage2_bytes": stage2_bytes,
    }


def verify_v3_bin(path: str) -> Dict[str, int]:
    with open(path, "rb") as f:
        return verify_v3_bytes(f.read())
