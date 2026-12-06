import math
import os
import copy
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# PERSIAN386 v6 — Wider Residual U-Net + Pure-Integer CFG
# - Channels: 32 -> 64 -> 128 -> 192 (~1.84M params, ~1.95 MB INT8, ~2.46 MB RAM)
# - Residual skip connections on all 7 _b blocks: relu6(bn(conv(x)) + x)
# - 2-Class Classifier-Free Guidance (0=general cat, 1=Persian, 2=null/uncond)
#   Precomputable into tb_cond & tb_uncond Q8.8 tables (zero runtime MLP on 386!)
# - Data: 5,653 AFHQv2 studio cat faces + 1,181 Oxford-IIIT XML cat faces
#         + 200 aligned Persian cat faces (XML-boosted)
# ============================================================

T_STEPS = 200
DDIM_STEPS = 50
CHANNELS = (64, 128, 224, 352)
USE_RESIDUAL = True
USE_BOT_ATTN = True
ATTN_DIM = 64
NUM_CLASSES = 3  # 0=general cat, 1=persian cat, 2=null (uncond)


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.999).float()


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def fake_quant_weight_per_channel_int8(w: torch.Tensor) -> torch.Tensor:
    """Straight-Through Estimator for per-output-channel symmetric INT8 weight quantization."""
    w_max = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    scale = w_max / 127.0
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (w_q - w).detach()


class ConvBNReLU6(nn.Module):
    def __init__(self, in_c, out_c, time_dim=None, residual=False):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1, bias=True)
        self.bn = nn.BatchNorm2d(out_c)
        self.time_proj = nn.Linear(time_dim, out_c) if time_dim is not None else None
        self.residual = residual and (in_c == out_c)
        self.qat_q88 = False
        self.qat_int8_w = False

    def forward(self, x, t_emb=None):
        if self.qat_int8_w:
            w_q = fake_quant_weight_per_channel_int8(self.conv.weight)
            h = F.conv2d(x, w_q, self.conv.bias, padding=1)
            h = self.bn(h)
        else:
            h = self.bn(self.conv(x))
        if self.time_proj is not None and t_emb is not None:
            h = h + self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        if self.residual:
            h = h + x
        out = F.relu6(h)
        if self.qat_q88:
            # Straight-Through Estimator for 386 Q8.8 fixed-point activations
            out = out + (torch.round(out * 256.0) / 256.0 - out).detach()
        return out


class BottleneckSelfAttn4x4(nn.Module):
    """Pure-integer-friendly 4x4 (16-token) single-head self-attention at the bottleneck."""
    def __init__(self, channels=256, attn_dim=64):
        super().__init__()
        self.attn_dim = attn_dim
        self.q_proj = nn.Conv2d(channels, attn_dim, 1, bias=True)
        self.k_proj = nn.Conv2d(channels, attn_dim, 1, bias=True)
        self.v_proj = nn.Conv2d(channels, attn_dim, 1, bias=True)
        self.o_proj = nn.Conv2d(attn_dim, channels, 1, bias=True)
        # Zero-init output projection so warm-starting from v8 starts identically at v8
        nn.init.zeros_(self.o_proj.weight)
        nn.init.zeros_(self.o_proj.bias)
        self.qat_q88 = False

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w
        q = self.q_proj(x).view(b, self.attn_dim, n)
        k = self.k_proj(x).view(b, self.attn_dim, n)
        v = self.v_proj(x).view(b, self.attn_dim, n)
        scores = torch.bmm(q.transpose(1, 2), k) * (1.0 / math.sqrt(self.attn_dim))
        attn = F.softmax(scores, dim=-1)
        ctx = torch.bmm(v, attn.transpose(1, 2)).view(b, self.attn_dim, h, w)
        out = F.relu6(x + self.o_proj(ctx))
        if self.qat_q88:
            out = out + (torch.round(out * 256.0) / 256.0 - out).detach()
        return out


class TinyUNet386(nn.Module):
    def __init__(self, time_dim=64, channels=CHANNELS, residual=USE_RESIDUAL, use_bot_attn=USE_BOT_ATTN, attn_dim=ATTN_DIM):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.channels = channels
        self.residual = residual
        self.use_bot_attn = use_bot_attn
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )
        self.class_emb = nn.Embedding(NUM_CLASSES, time_dim)

        # Encoder: 32 -> 16 -> 8 -> 4
        self.enc1_a = ConvBNReLU6(3, c1, time_dim, residual=False)
        self.enc1_b = ConvBNReLU6(c1, c1, residual=residual)
        self.enc2_a = ConvBNReLU6(c1, c2, time_dim, residual=False)
        self.enc2_b = ConvBNReLU6(c2, c2, residual=residual)
        self.enc3_a = ConvBNReLU6(c2, c3, time_dim, residual=False)
        self.enc3_b = ConvBNReLU6(c3, c3, residual=residual)
        # Bottleneck: 4x4 (full 32x32 receptive field + optional global self-attention!)
        self.bot_a = ConvBNReLU6(c3, c4, time_dim, residual=False)
        self.bot_b = ConvBNReLU6(c4, c4, residual=residual)
        self.bot_attn = BottleneckSelfAttn4x4(c4, attn_dim) if use_bot_attn else None
        # Decoder: 4 -> 8 -> 16 -> 32
        self.dec3_a = ConvBNReLU6(c4 + c3, c3, time_dim, residual=False)
        self.dec3_b = ConvBNReLU6(c3, c3, residual=residual)
        self.dec2_a = ConvBNReLU6(c3 + c2, c2, time_dim, residual=False)
        self.dec2_b = ConvBNReLU6(c2, c2, residual=residual)
        self.dec1_a = ConvBNReLU6(c2 + c1, c1, time_dim, residual=False)
        self.dec1_b = ConvBNReLU6(c1, c1, residual=residual)
        # Output
        self.out_conv = nn.Conv2d(c1, 3, 3, padding=1, bias=True)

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

        h = self.bot_b(self.bot_a(h, t_emb))
        if self.bot_attn is not None:
            h = self.bot_attn(h)

        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = torch.cat([h, s3], dim=1)
        h = self.dec3_b(self.dec3_a(h, t_emb))

        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = torch.cat([h, s2], dim=1)
        h = self.dec2_b(self.dec2_a(h, t_emb))

        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = torch.cat([h, s1], dim=1)
        h = self.dec1_b(self.dec1_a(h, t_emb))

        return self.out_conv(h)


@torch.no_grad()
def ddim_sample(model, n_samples, alphas_cumprod, device, steps=DDIM_STEPS, seed=42, cfg_scale=2.0, target_class=1):
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n_samples, 3, 32, 32), generator=g, device=device)

    y_cond = torch.full((n_samples,), target_class, device=device, dtype=torch.long)
    y_uncond = torch.full((n_samples,), 2, device=device, dtype=torch.long)

    ts = np.linspace(T_STEPS - 1, 0, steps, dtype=np.int64)
    for i in range(steps):
        t_cur = int(ts[i])
        t_tensor = torch.full((n_samples,), t_cur, device=device, dtype=torch.long)
        if cfg_scale > 1.0:
            eps_u = model(x, t_tensor, y_uncond)
            eps_c = model(x, t_tensor, y_cond)
            eps = eps_u + cfg_scale * (eps_c - eps_u)
        else:
            eps = model(x, t_tensor, y_cond)

        a_t = alphas_cumprod[t_cur]
        sqrt_a_t = math.sqrt(a_t)
        sqrt_one_minus_a_t = math.sqrt(1.0 - a_t)

        x0_pred = (x - sqrt_one_minus_a_t * eps) / sqrt_a_t
        x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

        if i == steps - 1:
            x = x0_pred
        else:
            t_next = int(ts[i + 1])
            a_next = alphas_cumprod[t_next]
            x = math.sqrt(a_next) * x0_pred + math.sqrt(1.0 - a_next) * eps

    imgs = ((x.clamp(-1, 1) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
    return imgs


def save_grid(imgs, path, cols=4, scale=4):
    n = len(imgs)
    rows = (n + cols - 1) // cols
    grid = Image.new("RGB", (cols * 32, rows * 32))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        grid.paste(Image.fromarray(im), (c * 32, r * 32))
    grid = grid.resize((cols * 32 * scale, rows * 32 * scale), Image.Resampling.NEAREST)
    grid.save(path)


def augment_batch(x36: torch.Tensor) -> torch.Tensor:
    """Random hflip + random 32x32 crop from 36x36 + mild brightness/contrast jitter."""
    b = x36.shape[0]
    # Vectorized random horizontal flip
    flip_mask = torch.rand((b, 1, 1, 1), device=x36.device) < 0.5
    x36 = torch.where(flip_mask, torch.flip(x36, dims=[3]), x36)
    # Random 32x32 crop from 36x36
    top = torch.randint(0, 5, (b,))
    left = torch.randint(0, 5, (b,))
    crops = [x36[k, :, top[k]:top[k]+32, left[k]:left[k]+32] for k in range(b)]
    x = torch.stack(crops, dim=0)
    scale = 1.0 + (torch.rand((b, 1, 1, 1), device=x.device) * 0.10 - 0.05)
    shift = torch.rand((b, 1, 1, 1), device=x.device) * 0.08 - 0.04
    return (x * scale + shift).clamp(-1.0, 1.0)


def recalibrate_bn(ema_model, x_all, y_all, sqrt_ac, sqrt_om_ac, device, batches=100, batch_size=64):
    ema_model.train()
    for m in ema_model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    n_data = x_all.shape[0]
    with torch.no_grad():
        for _ in range(batches):
            idx = torch.randint(0, n_data, (batch_size,), device=device)
            x0 = augment_batch(x_all[idx])
            y = y_all[idx].clone()
            drop = torch.rand(batch_size, device=device) < 0.15
            y[drop] = 2
            t = torch.randint(0, T_STEPS, (batch_size,), device=device)
            noise = torch.randn_like(x0)
            xt = sqrt_ac[t] * x0 + sqrt_om_ac[t] * noise
            _ = ema_model(xt, t, y)
    ema_model.eval()


def train_stage(
    name,
    model,
    ema_model,
    x_all,
    y_all,
    sqrt_ac,
    sqrt_om_ac,
    loss_weights,
    alphas_cumprod_np,
    device,
    epochs,
    warmup_epochs,
    base_lr,
    min_lr,
    batch_size,
    ema_warmup=True,
    log_every=50,
    sample_prefix=None,
    sample_every=100,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    n_data = x_all.shape[0]
    global_step = 0
    last_mse = 0.0

    for epoch in range(1, epochs + 1):
        if epoch <= warmup_epochs:
            lr = base_lr * (epoch / warmup_epochs)
        else:
            progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        perm = torch.randperm(n_data, device=device)
        total_mse = 0.0
        steps_in_epoch = 0

        for i in range(0, n_data, batch_size):
            idx = perm[i : i + batch_size]
            x0 = augment_batch(x_all[idx])
            y = y_all[idx].clone()
            # 15% CFG unconditional class dropout -> class 2
            drop = torch.rand(x0.shape[0], device=device) < 0.15
            y[drop] = 2

            t = torch.randint(0, T_STEPS, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            xt = sqrt_ac[t] * x0 + sqrt_om_ac[t] * noise

            pred = model(xt, t, y)
            per_sample_mse = F.mse_loss(pred, noise, reduction="none").mean(dim=(1, 2, 3))
            loss = (per_sample_mse * loss_weights[t]).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            global_step += 1
            ema_decay = min(0.997, (1.0 + global_step) / (10.0 + global_step)) if ema_warmup else 0.996
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b)

            total_mse += per_sample_mse.mean().item()
            steps_in_epoch += 1

        last_mse = total_mse / steps_in_epoch
        if epoch % log_every == 0 or epoch == 1 or epoch == epochs:
            print(f"[{name}] Epoch {epoch:4d}/{epochs} | mse={last_mse:.4f} | lr={lr:.5f}", flush=True)
        if sample_prefix and (epoch % sample_every == 0 or epoch == epochs):
            samples = ddim_sample(ema_model, 16, alphas_cumprod_np, device, steps=DDIM_STEPS, cfg_scale=2.0, target_class=1)
            save_grid(samples, f"out/{sample_prefix}_ep{epoch:04d}.png", cols=4, scale=4)

    return last_mse


def set_qat(model, q88: bool, int8_w: bool):
    for m in model.modules():
        if isinstance(m, ConvBNReLU6):
            m.qat_q88 = q88
            m.qat_int8_w = int8_w
        elif isinstance(m, BottleneckSelfAttn4x4):
            m.qat_q88 = q88


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training v15 (8MB Max-Memory 64->128->224->352 Residual U-Net + 4x4 Integer Self-Attention + CFG) on: {device}", flush=True)

    betas = cosine_beta_schedule(T_STEPS).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_np = alphas_cumprod.cpu().numpy()
    sqrt_ac = torch.sqrt(alphas_cumprod).view(-1, 1, 1, 1)
    sqrt_om_ac = torch.sqrt(1.0 - alphas_cumprod).view(-1, 1, 1, 1)

    snr = alphas_cumprod / (1.0 - alphas_cumprod).clamp(min=1e-6)
    stage1_weights = (torch.minimum(snr, torch.full_like(snr, 5.0)) / snr.clamp(min=1e-6)).clamp(min=0.45)
    stage2_weights = torch.ones_like(snr)

    model = TinyUNet386(time_dim=64, channels=CHANNELS, residual=USE_RESIDUAL, use_bot_attn=USE_BOT_ATTN, attn_dim=ATTN_DIM).to(device)
    nn.init.xavier_uniform_(model.bot_attn.o_proj.weight)
    ema_model = copy.deepcopy(model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Training v15 from scratch: {n_params:,} params (channels={CHANNELS}, residual={USE_RESIDUAL}, bot_attn={USE_BOT_ATTN})", flush=True)
    os.makedirs("out", exist_ok=True)

    afhq = np.load("data/afhq_cats_36.npy")
    ox_cats = np.load("data/all_cats_xml_36.npy")
    p_all = np.load("data/persian_36.npy")
    p_xml = np.load("data/persian_xml_36.npy")
    p_mined = np.load("data/afhq_persian_mined_36.npy")[:250]

    gen_cats = np.concatenate([afhq, ox_cats], axis=0)  # 6,834
    persian_base = np.concatenate([p_all, p_xml, p_mined], axis=0)  # 550
    persian_up = np.concatenate([persian_base] * 4, axis=0)  # 2,200

    x_s1 = np.concatenate([gen_cats, persian_up], axis=0)
    y_s1 = np.concatenate([np.zeros(len(gen_cats), dtype=np.int64), np.ones(len(persian_up), dtype=np.int64)], axis=0)
    x_s1 = (torch.from_numpy(x_s1).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    y_s1 = torch.from_numpy(y_s1).long().to(device)
    print(f"Stage 1 joint CFG + 4x4 Self-Attn dataset: {x_s1.shape}", flush=True)

    # ---- STAGE 1: Joint Training (280 epochs) ----
    train_stage(
        name="v15-Stage1-MaxMem",
        model=model,
        ema_model=ema_model,
        x_all=x_s1,
        y_all=y_s1,
        sqrt_ac=sqrt_ac,
        sqrt_om_ac=sqrt_om_ac,
        loss_weights=stage1_weights,
        alphas_cumprod_np=alphas_cumprod_np,
        device=device,
        epochs=280,
        warmup_epochs=15,
        base_lr=1.0e-3,
        min_lr=8.0e-5,
        batch_size=128,
        ema_warmup=True,
        log_every=56,
        sample_prefix="v15_stage1",
        sample_every=280,
    )

    model.load_state_dict(ema_model.state_dict())

    # ---- STAGE 2: Persian-Heavy Unweighted MSE + Q8.8 QAT (220 epochs) ----
    rng = np.random.default_rng(1515)
    gen_sub = gen_cats[rng.choice(len(gen_cats), size=600, replace=False)]
    persian_s2 = np.concatenate([persian_base] * 5, axis=0)  # 2,750
    x_s2 = np.concatenate([gen_sub, persian_s2], axis=0)
    y_s2 = np.concatenate([np.zeros(len(gen_sub), dtype=np.int64), np.ones(len(persian_s2), dtype=np.int64)], axis=0)
    x_s2 = (torch.from_numpy(x_s2).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    y_s2 = torch.from_numpy(y_s2).long().to(device)
    print(f"Stage 2 Persian CFG + Q8.8 QAT dataset: {x_s2.shape}", flush=True)

    set_qat(model, q88=True, int8_w=False)
    train_stage(
        name="v15-Stage2-PersianMaxMem",
        model=model,
        ema_model=ema_model,
        x_all=x_s2,
        y_all=y_s2,
        sqrt_ac=sqrt_ac,
        sqrt_om_ac=sqrt_om_ac,
        loss_weights=stage2_weights,
        alphas_cumprod_np=alphas_cumprod_np,
        device=device,
        epochs=220,
        warmup_epochs=10,
        base_lr=2.0e-4,
        min_lr=5.0e-6,
        batch_size=128,
        ema_warmup=False,
        log_every=44,
        sample_prefix="v15_samples",
        sample_every=220,
    )
    set_qat(model, q88=False, int8_w=False)

    print("Recalibrating EMA BatchNorm running stats (250 batches)...", flush=True)
    recalibrate_bn(ema_model, x_s2, y_s2, sqrt_ac, sqrt_om_ac, device, batches=250, batch_size=64)

    for steps in [40, 50]:
        for w in [2.0, 2.5]:
            s = ddim_sample(ema_model, 16, alphas_cumprod_np, device, steps=steps, cfg_scale=w, target_class=1)
            fname = f"out/v15_32_s{steps}_cfg_{str(w).replace('.', '_')}.png"
            save_grid(s, fname, cols=4, scale=4)
            print(f"Saved {fname}", flush=True)

    torch.save(
        {
            "model": ema_model.state_dict(),
            "alphas_cumprod": alphas_cumprod_np,
            "T_STEPS": T_STEPS,
            "DDIM_STEPS": DDIM_STEPS,
            "channels": CHANNELS,
            "residual": USE_RESIDUAL,
            "use_bot_attn": USE_BOT_ATTN,
            "attn_dim": ATTN_DIM,
            "num_classes": NUM_CLASSES,
        },
        "out/persian_unet386_v15.pt",
    )
    print("Saved v15 checkpoint to out/persian_unet386_v15.pt", flush=True)


if __name__ == "__main__":
    main()
