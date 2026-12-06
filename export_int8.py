import math
import os
import sys
import struct
import numpy as np
import torch
from train import TinyUNet386, T_STEPS, DDIM_STEPS, CHANNELS, USE_RESIDUAL

MAGIC = b"PCAT386\x00"  # 8 bytes


def fold_conv_bn(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d):
    w = conv.weight.detach().float()
    b = conv.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    eps = bn.eps

    std = torch.sqrt(var + eps)
    scale = gamma / std
    w_fold = w * scale.view(-1, 1, 1, 1)
    b_fold = beta + (b - mean) * scale
    return w_fold.cpu().numpy(), b_fold.cpu().numpy()


def quantize_layer(w_np, b_np, tb_cond_np=None, tb_uncond_np=None, q_one=256.0):
    out_c = w_np.shape[0]
    w_q = np.zeros_like(w_np, dtype=np.int8)
    scale_q16 = np.zeros((out_c,), dtype=np.int32)
    for oc in range(out_c):
        w_max = float(np.max(np.abs(w_np[oc])))
        if w_max < 1e-8:
            w_max = 1e-8
        w_q[oc] = np.clip(np.round(w_np[oc] * (127.0 / w_max)), -127, 127).astype(np.int8)
        scale_q16[oc] = int(round((w_max / 127.0) * 65536.0))
    b_q = np.round(b_np * q_one).astype(np.int32)
    tb_c_q = None
    tb_u_q = None
    if tb_cond_np is not None:
        tb_c_q = np.clip(np.round(tb_cond_np * q_one), -32768, 32767).astype(np.int16)
    if tb_uncond_np is not None:
        tb_u_q = np.clip(np.round(tb_uncond_np * q_one), -32768, 32767).astype(np.int16)
    return w_q, scale_q16, b_q, tb_c_q, tb_u_q


def main():
    use_q411 = "--q411" in sys.argv
    pos_args = [a for a in sys.argv[1:] if a != "--q411"]
    ckpt_path = pos_args[0] if len(pos_args) > 0 else "out/persian_unet386_v15.pt"
    cfg_scale = float(pos_args[1]) if len(pos_args) > 1 else 2.5
    sr64_path = pos_args[2] if len(pos_args) > 2 else None
    ddim_steps = int(pos_args[3]) if len(pos_args) > 3 else DDIM_STEPS
    q_one = 2048.0 if use_q411 else 256.0
    cfg_scale_q8 = int(round(cfg_scale * 256.0))
    use_cfg = cfg_scale_q8 > 256
    use_sr64 = sr64_path is not None and os.path.exists(sr64_path)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    channels = tuple(ckpt.get("channels", CHANNELS))
    residual = bool(ckpt.get("residual", USE_RESIDUAL))
    use_bot_attn = bool(ckpt.get("use_bot_attn", False))
    attn_dim = int(ckpt.get("attn_dim", 64))
    flags = (1 if residual else 0) | (2 if use_bot_attn else 0) | (4 if use_sr64 else 0) | (8 if use_q411 else 0)

    model = TinyUNet386(time_dim=64, channels=channels, residual=residual, use_bot_attn=use_bot_attn, attn_dim=attn_dim)
    model.load_state_dict(ckpt["model"])
    model.eval()

    alphas_cumprod = ckpt["alphas_cumprod"]
    ts = np.linspace(T_STEPS - 1, 0, ddim_steps, dtype=np.int64)

    with torch.no_grad():
        t_tensor = torch.from_numpy(ts).long()
        t_base = model.time_mlp(t_tensor)
        t_embs_cond = t_base + model.class_emb(torch.ones_like(t_tensor))     # class 1 = Persian
        t_embs_uncond = t_base + model.class_emb(torch.full_like(t_tensor, 2)) # class 2 = uncond

    layers = [
        ("enc1_a", model.enc1_a, True),
        ("enc1_b", model.enc1_b, False),
        ("enc2_a", model.enc2_a, True),
        ("enc2_b", model.enc2_b, False),
        ("enc3_a", model.enc3_a, True),
        ("enc3_b", model.enc3_b, False),
        ("bot_a",  model.bot_a,  True),
        ("bot_b",  model.bot_b,  False),
        ("dec3_a", model.dec3_a, True),
        ("dec3_b", model.dec3_b, False),
        ("dec2_a", model.dec2_a, True),
        ("dec2_b", model.dec2_b, False),
        ("dec1_a", model.dec1_a, True),
        ("dec1_b", model.dec1_b, False),
    ]

    out_path = "PERSIAN.BIN"
    with open(out_path, "wb") as f:
        # PERSIAN.BIN v2 Header:
        # magic(8), version(u32=2), ddim_steps(u32), num_layers(u32), cfg_scale_q8(u32), flags(u32)
        f.write(MAGIC)
        f.write(struct.pack("<IIIII", 2, ddim_steps, len(layers) + 1, cfg_scale_q8, flags))

        # DDIM schedule table (ddim_steps entries of 4 int32 Q16.16 values)
        for i in range(ddim_steps):
            a_t = float(alphas_cumprod[int(ts[i])])
            inv_sqrt_a_t = int(round((1.0 / math.sqrt(a_t)) * 65536.0))
            sqrt_om_a_t = int(round(math.sqrt(1.0 - a_t) * 65536.0))
            if i == ddim_steps - 1:
                sqrt_a_next = 65536
                sqrt_om_a_next = 0
            else:
                a_next = float(alphas_cumprod[int(ts[i + 1])])
                sqrt_a_next = int(round(math.sqrt(a_next) * 65536.0))
                sqrt_om_a_next = int(round(math.sqrt(1.0 - a_next) * 65536.0))
            f.write(struct.pack("<iiii", inv_sqrt_a_t, sqrt_om_a_t, sqrt_a_next, sqrt_om_a_next))

        # 14 ConvBNReLU6 layers
        total_weights = 0
        for name, block, has_time in layers:
            w_np, b_np = fold_conv_bn(block.conv, block.bn)
            tb_c_np, tb_u_np = None, None
            if has_time:
                with torch.no_grad():
                    tb_c_np = block.time_proj(t_embs_cond).cpu().numpy()
                    if use_cfg:
                        tb_u_np = block.time_proj(t_embs_uncond).cpu().numpy()
            w_q, scale_q16, b_q88, tb_c_q88, tb_u_q88 = quantize_layer(w_np, b_np, tb_c_np, tb_u_np, q_one=q_one)
            out_c, in_c, _, _ = w_q.shape
            f.write(struct.pack("<IIII", in_c, out_c, 1 if has_time else 0, 1))
            f.write(scale_q16.tobytes())
            f.write(w_q.tobytes())
            f.write(b_q88.tobytes())
            if tb_c_q88 is not None:
                f.write(tb_c_q88.tobytes())
                if tb_u_q88 is not None:
                    f.write(tb_u_q88.tobytes())
            total_weights += w_q.size
            print(f"Exported {name:8s}: {in_c:3d} -> {out_c:3d} | max_scale_q16={int(scale_q16.max()):6d} | time={has_time} | res={block.residual}")

        # Final output conv
        w_np = model.out_conv.weight.detach().float().cpu().numpy()
        b_np = model.out_conv.bias.detach().float().cpu().numpy()
        w_q, scale_q16, b_q88, _, _ = quantize_layer(w_np, b_np, q_one=q_one)
        out_c, in_c, _, _ = w_q.shape
        f.write(struct.pack("<IIII", in_c, out_c, 0, 0))
        f.write(scale_q16.tobytes())
        f.write(w_q.tobytes())
        f.write(b_q88.tobytes())
        total_weights += w_q.size
        print(f"Exported {'out_conv':8s}: {in_c:3d} -> {out_c:3d} | max_scale_q16={int(scale_q16.max()):6d} | time=False")

        # Optional 4x4 Bottleneck Pure-Integer Self-Attention (flags & 2): 4 x 1x1 convs (q, k, v, o)
        if use_bot_attn and model.bot_attn is not None:
            for aname, proj in [
                ("attn_q", model.bot_attn.q_proj),
                ("attn_k", model.bot_attn.k_proj),
                ("attn_v", model.bot_attn.v_proj),
                ("attn_o", model.bot_attn.o_proj),
            ]:
                w_np = proj.weight.detach().float().cpu().numpy()  # (out_c, in_c, 1, 1)
                b_np = proj.bias.detach().float().cpu().numpy()
                w_q, scale_q16, b_q88, _, _ = quantize_layer(w_np, b_np, q_one=q_one)
                out_c, in_c, _, _ = w_q.shape
                f.write(struct.pack("<II", in_c, out_c))
                f.write(scale_q16.tobytes())
                f.write(w_q.reshape(out_c, in_c).tobytes())
                f.write(b_q88.tobytes())
                total_weights += w_q.size
                print(f"Exported {aname:8s}: {in_c:3d} -> {out_c:3d} (1x1) | max_scale_q16={int(scale_q16.max()):6d}")

        # Optional 2x Pure-Integer Super-Resolution Refiner (flags & 4): 5 x Conv3x3 layers
        if use_sr64:
            from train_sr64 import SRNet64
            sr_ckpt = torch.load(sr64_path, map_location="cpu", weights_only=False)
            sr = SRNet64(c=int(sr_ckpt.get("channels", 32)))
            sr.load_state_dict(sr_ckpt["model"])
            sr.eval()
            for sname, block in [("sr0", sr.sr0), ("sr1", sr.sr1), ("sr2", sr.sr2), ("sr3", sr.sr3)]:
                w_np, b_np = fold_conv_bn(block.conv, block.bn)
                w_q, scale_q16, b_q88, _, _ = quantize_layer(w_np, b_np, q_one=q_one)
                out_c, in_c, _, _ = w_q.shape
                f.write(struct.pack("<IIII", in_c, out_c, 0, 1))
                f.write(scale_q16.tobytes())
                f.write(w_q.tobytes())
                f.write(b_q88.tobytes())
                total_weights += w_q.size
                print(f"Exported {sname:8s}: {in_c:3d} -> {out_c:3d} (SR 3x3) | max_scale_q16={int(scale_q16.max()):6d} | res={block.residual}")
            # Final sr4 conv (no BN, no ReLU6)
            w_np = sr.sr4.weight.detach().float().cpu().numpy()
            b_np = sr.sr4.bias.detach().float().cpu().numpy()
            w_q, scale_q16, b_q88, _, _ = quantize_layer(w_np, b_np, q_one=q_one)
            out_c, in_c, _, _ = w_q.shape
            f.write(struct.pack("<IIII", in_c, out_c, 0, 0))
            f.write(scale_q16.tobytes())
            f.write(w_q.tobytes())
            f.write(b_q88.tobytes())
            total_weights += w_q.size
            print(f"Exported {'sr4':8s}: {in_c:3d} -> {out_c:3d} (SR 3x3) | max_scale_q16={int(scale_q16.max()):6d} | res=False")

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"\nWrote {out_path} (v2, cfg={cfg_scale:.2f} [q8={cfg_scale_q8}], flags={flags}): {size_kb:.1f} KB ({total_weights:,} int8 weights)")


if __name__ == "__main__":
    main()
