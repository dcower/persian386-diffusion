import math
import struct
import numpy as np
import torch
from train import TinyUNet386, T_STEPS, DDIM_STEPS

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


def quantize_layer(w_np, b_np, time_bias_np=None):
    """
    Per-output-channel symmetric INT8 quantization.
    w_np: (out_c, in_c, 3, 3) float32
    b_np: (out_c,) float32
    time_bias_np: (DDIM_STEPS, out_c) float32 or None
    Returns:
      w_q: int8 (out_c, in_c, 3, 3)
      scale_q16: int32 (out_c,)  (w_max[oc] / 127.0 * 65536)
      b_q88: int32 (out_c,)  (b * 256)
      tb_q88: int16 (DDIM_STEPS, out_c) or None
    """
    out_c = w_np.shape[0]
    w_q = np.zeros_like(w_np, dtype=np.int8)
    scale_q16 = np.zeros((out_c,), dtype=np.int32)
    for oc in range(out_c):
        w_max = float(np.max(np.abs(w_np[oc])))
        if w_max < 1e-8:
            w_max = 1e-8
        w_q[oc] = np.clip(np.round(w_np[oc] * (127.0 / w_max)), -127, 127).astype(np.int8)
        scale_q16[oc] = int(round((w_max / 127.0) * 65536.0))
    b_q88 = np.round(b_np * 256.0).astype(np.int32)
    tb_q88 = None
    if time_bias_np is not None:
        tb_q88 = np.clip(np.round(time_bias_np * 256.0), -32768, 32767).astype(np.int16)
    return w_q, scale_q16, b_q88, tb_q88


def main():
    ckpt = torch.load("out/persian_unet386.pt", map_location="cpu", weights_only=False)
    model = TinyUNet386()
    model.load_state_dict(ckpt["model"])
    model.eval()

    alphas_cumprod = ckpt["alphas_cumprod"]
    ts = np.linspace(T_STEPS - 1, 0, DDIM_STEPS, dtype=np.int64)

    with torch.no_grad():
        t_tensor = torch.from_numpy(ts).long()
        t_embs = model.time_mlp(t_tensor)  # (DDIM_STEPS, 32)

    layers = [
        ("enc1_a", model.enc1_a, True),
        ("enc1_b", model.enc1_b, False),
        ("enc2_a", model.enc2_a, True),
        ("enc2_b", model.enc2_b, False),
        ("bot_a",  model.bot_a,  True),
        ("bot_b",  model.bot_b,  False),
        ("dec2_a", model.dec2_a, True),
        ("dec2_b", model.dec2_b, False),
        ("dec1_a", model.dec1_a, True),
        ("dec1_b", model.dec1_b, False),
    ]

    out_path = "PERSIAN.BIN"
    with open(out_path, "wb") as f:
        # Header: magic(8), version(u32), ddim_steps(u32), num_layers(u32)
        f.write(MAGIC)
        f.write(struct.pack("<III", 1, DDIM_STEPS, len(layers) + 1))

        # DDIM schedule table (DDIM_STEPS entries of 4 int32 Q16.16 values)
        for i in range(DDIM_STEPS):
            a_t = float(alphas_cumprod[int(ts[i])])
            inv_sqrt_a_t = int(round((1.0 / math.sqrt(a_t)) * 65536.0))
            sqrt_om_a_t = int(round(math.sqrt(1.0 - a_t) * 65536.0))
            if i == DDIM_STEPS - 1:
                sqrt_a_next = 65536
                sqrt_om_a_next = 0
            else:
                a_next = float(alphas_cumprod[int(ts[i + 1])])
                sqrt_a_next = int(round(math.sqrt(a_next) * 65536.0))
                sqrt_om_a_next = int(round(math.sqrt(1.0 - a_next) * 65536.0))
            f.write(struct.pack("<iiii", inv_sqrt_a_t, sqrt_om_a_t, sqrt_a_next, sqrt_om_a_next))

        # 10 ConvBNReLU6 layers
        total_weights = 0
        for name, block, has_time in layers:
            w_np, b_np = fold_conv_bn(block.conv, block.bn)
            tb_np = None
            if has_time:
                with torch.no_grad():
                    tb_np = block.time_proj(t_embs).cpu().numpy()
            w_q, scale_q16, b_q88, tb_q88 = quantize_layer(w_np, b_np, tb_np)
            out_c, in_c, _, _ = w_q.shape
            f.write(struct.pack("<IIII", in_c, out_c, 1 if has_time else 0, 1))
            f.write(scale_q16.tobytes())
            f.write(w_q.tobytes())
            f.write(b_q88.tobytes())
            if tb_q88 is not None:
                f.write(tb_q88.tobytes())
            total_weights += w_q.size
            print(f"Exported {name:8s}: {in_c:2d} -> {out_c:2d} | max_scale_q16={int(scale_q16.max()):6d} | time={has_time}")

        # Final output conv (no BN, no ReLU6, no time)
        w_np = model.out_conv.weight.detach().float().cpu().numpy()
        b_np = model.out_conv.bias.detach().float().cpu().numpy()
        w_q, scale_q16, b_q88, _ = quantize_layer(w_np, b_np, None)
        out_c, in_c, _, _ = w_q.shape
        f.write(struct.pack("<IIII", in_c, out_c, 0, 0))
        f.write(scale_q16.tobytes())
        f.write(w_q.tobytes())
        f.write(b_q88.tobytes())
        total_weights += w_q.size
        print(f"Exported {'out_conv':8s}: {in_c:2d} -> {out_c:2d} | max_scale_q16={int(scale_q16.max()):6d} | time=False")

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"\nWrote {out_path}: {size_kb:.1f} KB ({total_weights:,} int8 weights)")


import os
if __name__ == "__main__":
    main()
