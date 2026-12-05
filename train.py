import math
import os
import copy
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 386-Friendly Tiny Diffusion U-Net (32x32 RGB, ~115K params)
# - Standard Conv3x3 + BatchNorm2d (folded at export!) + ReLU6
# - Precomputable per-layer time bias (zero runtime MLP on 386)
# ============================================================

T_STEPS = 200
DDIM_STEPS = 20


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.999).float()


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ConvBNReLU6(nn.Module):
    def __init__(self, in_c, out_c, time_dim=None):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1, bias=True)
        self.bn = nn.BatchNorm2d(out_c)
        self.time_proj = nn.Linear(time_dim, out_c) if time_dim is not None else None

    def forward(self, x, t_emb=None):
        h = self.bn(self.conv(x))
        if self.time_proj is not None and t_emb is not None:
            h = h + self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        return F.relu6(h)


class TinyUNet386(nn.Module):
    def __init__(self, time_dim=32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )
        # Encoder
        self.enc1_a = ConvBNReLU6(3, 16, time_dim)
        self.enc1_b = ConvBNReLU6(16, 16)
        self.enc2_a = ConvBNReLU6(16, 32, time_dim)
        self.enc2_b = ConvBNReLU6(32, 32)
        # Bottleneck
        self.bot_a = ConvBNReLU6(32, 64, time_dim)
        self.bot_b = ConvBNReLU6(64, 64)
        # Decoder
        self.dec2_a = ConvBNReLU6(64 + 32, 32, time_dim)
        self.dec2_b = ConvBNReLU6(32, 32)
        self.dec1_a = ConvBNReLU6(32 + 16, 16, time_dim)
        self.dec1_b = ConvBNReLU6(16, 16)
        # Output
        self.out_conv = nn.Conv2d(16, 3, 3, padding=1, bias=True)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        s1 = self.enc1_b(self.enc1_a(x, t_emb))
        h = F.avg_pool2d(s1, 2)

        s2 = self.enc2_b(self.enc2_a(h, t_emb))
        h = F.avg_pool2d(s2, 2)

        h = self.bot_b(self.bot_a(h, t_emb))

        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = torch.cat([h, s2], dim=1)
        h = self.dec2_b(self.dec2_a(h, t_emb))

        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = torch.cat([h, s1], dim=1)
        h = self.dec1_b(self.dec1_a(h, t_emb))

        return self.out_conv(h)


@torch.no_grad()
def ddim_sample(model, n_samples, alphas_cumprod, device, steps=DDIM_STEPS, seed=42):
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n_samples, 3, 32, 32), generator=g, device=device)

    # Evenly spaced timesteps from T-1 down to 0
    ts = np.linspace(T_STEPS - 1, 0, steps, dtype=np.int64)
    for i in range(steps):
        t_cur = int(ts[i])
        t_tensor = torch.full((n_samples,), t_cur, device=device, dtype=torch.long)
        eps = model(x, t_tensor)

        a_t = alphas_cumprod[t_cur]
        sqrt_a_t = math.sqrt(a_t)
        sqrt_one_minus_a_t = math.sqrt(1.0 - a_t)

        # Predict x0 and clip to [-1, 1]
        x0_pred = (x - sqrt_one_minus_a_t * eps) / sqrt_a_t
        x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

        if i == steps - 1:
            x = x0_pred
        else:
            t_next = int(ts[i + 1])
            a_next = alphas_cumprod[t_next]
            # DDIM deterministic update (eta=0)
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


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on device: {device}")

    data = np.load("data/persian_32.npy")  # (N, 32, 32, 3) uint8
    print(f"Loaded dataset: {data.shape}")

    # Convert to float32 in [-1, 1], NCHW
    x_all = torch.from_numpy(data).float().permute(0, 3, 1, 2) / 127.5 - 1.0
    # Augment with horizontal flips
    x_all = torch.cat([x_all, torch.flip(x_all, dims=[3])], dim=0).to(device)
    print(f"With horizontal flip augmentation: {x_all.shape}")

    betas = cosine_beta_schedule(T_STEPS).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_np = alphas_cumprod.cpu().numpy()
    sqrt_ac = torch.sqrt(alphas_cumprod).view(-1, 1, 1, 1)
    sqrt_om_ac = torch.sqrt(1.0 - alphas_cumprod).view(-1, 1, 1, 1)

    model = TinyUNet386().to(device)
    ema_model = copy.deepcopy(model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = 800
    batch_size = 64
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    os.makedirs("out", exist_ok=True)
    n_data = x_all.shape[0]

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_data, device=device)
        total_loss = 0.0
        steps_in_epoch = 0

        for i in range(0, n_data, batch_size):
            idx = perm[i : i + batch_size]
            x0 = x_all[idx]

            # Light random brightness/contrast jitter for generalization
            scale = 1.0 + (torch.rand((x0.shape[0], 1, 1, 1), device=device) - 0.5) * 0.1
            x0 = (x0 * scale).clamp(-1.0, 1.0)

            t = torch.randint(0, T_STEPS, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            xt = sqrt_ac[t] * x0 + sqrt_om_ac[t] * noise

            pred = model(xt, t)
            loss = F.mse_loss(pred, noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # EMA update
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(0.992).add_(p, alpha=0.008)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b)

            total_loss += loss.item()
            steps_in_epoch += 1

        scheduler.step()

        if epoch % 100 == 0 or epoch == 1:
            avg_loss = total_loss / steps_in_epoch
            print(f"Epoch {epoch:4d}/{epochs} | loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.5f}")
            if epoch % 200 == 0:
                samples = ddim_sample(ema_model, 16, alphas_cumprod_np, device, steps=DDIM_STEPS)
                save_grid(samples, f"out/samples_ep{epoch:04d}.png", cols=4, scale=4)

    torch.save(
        {
            "model": ema_model.state_dict(),
            "alphas_cumprod": alphas_cumprod_np,
            "T_STEPS": T_STEPS,
            "DDIM_STEPS": DDIM_STEPS,
        },
        "out/persian_unet386.pt",
    )
    print("Saved checkpoint to out/persian_unet386.pt")


if __name__ == "__main__":
    main()
