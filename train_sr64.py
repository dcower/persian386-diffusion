"""
PERSIAN386 v12 — Pure-Integer 2x Super-Resolution Refiner (32x32 -> 64x64)
5 tiny Conv3x3 layers (3 -> 32 -> 32 -> 32 -> 32 -> 3, ~30 KB INT8 weights,
0 extra static RAM on 386 by reusing buf_a/buf_b) trained with L1 + ResNet18
perceptual feature loss + Q8.8 STE QAT on 5,653 native 64x64 AFHQv2 studio
cat faces + 200 aligned 64x64 Oxford-IIIT Persian cat faces.
"""
import math
import os
import copy
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from datasets import load_dataset
from prepare_data import crop_square_around_box, crop_from_trimap
from train import TinyUNet386, ddim_sample, T_STEPS, DDIM_STEPS


class SRConvBNReLU6(nn.Module):
    def __init__(self, in_c, out_c, residual=False):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1, bias=True)
        self.bn = nn.BatchNorm2d(out_c)
        self.residual = residual and (in_c == out_c)
        self.qat_q88 = False

    def forward(self, x):
        h = self.bn(self.conv(x))
        if self.residual:
            h = h + x
        out = F.relu6(h)
        if self.qat_q88:
            out = out + (torch.round(out * 256.0) / 256.0 - out).detach()
        return out


class SRNet64(nn.Module):
    """5-layer pure-integer 2x Super-Resolution Refiner (32x32 -> 64x64)."""
    def __init__(self, c=32):
        super().__init__()
        self.sr0 = SRConvBNReLU6(3, c, residual=False)
        self.sr1 = SRConvBNReLU6(c, c, residual=True)
        self.sr2 = SRConvBNReLU6(c, c, residual=True)
        self.sr3 = SRConvBNReLU6(c, c, residual=True)
        self.sr4 = nn.Conv2d(c, 3, 3, padding=1, bias=True)
        nn.init.zeros_(self.sr4.weight)
        nn.init.zeros_(self.sr4.bias)

    def forward(self, x32):
        x64_up = F.interpolate(x32, scale_factor=2, mode="nearest")
        h = self.sr0(x64_up)
        h = self.sr1(h)
        h = self.sr2(h)
        h = self.sr3(h)
        delta = self.sr4(h)
        return (x64_up + delta).clamp(-1.0, 1.0)


class ResNetPerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        rn = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(device).eval()
        for p in rn.parameters():
            p.requires_grad_(False)
        self.stem = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool)
        self.l1 = rn.layer1
        self.l2 = rn.layer2
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def _norm(self, x):
        # x in [-1, 1] -> [0, 1] -> ImageNet norm, upsample 64 -> 128 for crisp ResNet features
        x01 = (x + 1.0) * 0.5
        x128 = F.interpolate(x01, size=(128, 128), mode="bilinear", align_corners=False)
        return (x128 - self.mean) / self.std

    def forward(self, pred, target):
        xp = self.stem(self._norm(pred))
        xt = self.stem(self._norm(target))
        p1, t1 = self.l1(xp), self.l1(xt)
        p2, t2 = self.l2(p1), self.l2(t1)
        return F.l1_loss(p1, t1) + F.l1_loss(p2, t2)


def ensure_64px_datasets():
    afhq64_path = "data/afhq_cats_64.npy"
    if not os.path.exists(afhq64_path):
        print("Building data/afhq_cats_64.npy from local zzsi/afhq64_16k cache...", flush=True)
        ds = load_dataset("zzsi/afhq64_16k", split="train+val")
        imgs = [np.array(row["image"].convert("RGB").resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8) for row in ds if row["label"] == 1]
        arr = np.stack(imgs, axis=0)
        np.save(afhq64_path, arr)
        print(f"Saved {afhq64_path}: {arr.shape}", flush=True)

    p64_path = "data/persian_faces_64.npy"
    if not os.path.exists(p64_path):
        print("Building data/persian_faces_64.npy from local oxford-iiit-pet + annotations...", flush=True)
        ds = load_dataset("timm/oxford-iiit-pet", split="train+test")
        persian_idx = ds.features["label"].names.index("persian")
        xml_dir = "data/annotations/xmls"
        trimap_dir = "data/annotations/trimaps"
        imgs = []
        for row in ds:
            if row["label"] != persian_idx:
                continue
            img = row["image"].convert("RGB")
            img_id = row["image_id"]
            xml_path = os.path.join(xml_dir, f"{img_id}.xml")
            trimap_path = os.path.join(trimap_dir, f"{img_id}.png")
            if os.path.exists(xml_path):
                tree = ET.parse(xml_path)
                bb = tree.find(".//bndbox")
                sq = crop_square_around_box(
                    img,
                    float(bb.find("xmin").text),
                    float(bb.find("ymin").text),
                    float(bb.find("xmax").text),
                    float(bb.find("ymax").text),
                    pad=1.35,
                )
            elif os.path.exists(trimap_path):
                sq = crop_from_trimap(img, trimap_path)
            else:
                w, h = img.size
                m = min(w, h)
                sq = img.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
            imgs.append(np.array(sq.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8))
        arr = np.stack(imgs, axis=0)
        np.save(p64_path, arr)
        print(f"Saved {p64_path}: {arr.shape}", flush=True)


def make_degraded_32(y64: torch.Tensor) -> torch.Tensor:
    """Create realistic 32x32 diffusion-like inputs from clean 64x64 targets."""
    mode_r = torch.rand(1).item()
    if mode_r < 0.5:
        x32 = F.interpolate(y64, size=(32, 32), mode="area")
    elif mode_r < 0.8:
        x32 = F.interpolate(y64, size=(32, 32), mode="bilinear", align_corners=False, antialias=True)
    else:
        x32 = F.interpolate(y64, size=(32, 32), mode="bicubic", align_corners=False, antialias=True)
    # Mild diffusion-like residual noise (sigma 0..0.03) + Q8.8 rounding
    sigma = torch.rand((y64.shape[0], 1, 1, 1), device=y64.device) * 0.03
    x32 = (x32 + torch.randn_like(x32) * sigma).clamp(-1.0, 1.0)
    x32 = torch.round(x32 * 256.0) / 256.0
    return x32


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


def main():
    ensure_64px_datasets()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training SRNet64 (Pure-Integer 32x32 -> 64x64 Refiner) on: {device}", flush=True)

    afhq64 = np.load("data/afhq_cats_64.npy")
    p64 = np.load("data/persian_faces_64.npy")
    # 5,653 AFHQ64 + 10x 200 Persian64 = 7,653 crisp 64x64 cat faces
    all64 = np.concatenate([afhq64] + [p64] * 10, axis=0)
    y_all = (torch.from_numpy(all64).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    print(f"SR64 dataset: {y_all.shape}", flush=True)

    sr = SRNet64(c=32).to(device)
    ema_sr = copy.deepcopy(sr).to(device)
    perc_loss = ResNetPerceptualLoss(device)
    n_params = sum(p.numel() for p in sr.parameters())
    print(f"SRNet64 parameters: {n_params:,}", flush=True)

    epochs = 80
    batch_size = 64
    base_lr = 1.5e-3
    min_lr = 2.0e-5
    optimizer = torch.optim.AdamW(sr.parameters(), lr=base_lr, weight_decay=1e-4)
    n_data = y_all.shape[0]
    global_step = 0

    for epoch in range(1, epochs + 1):
        # Enable Q8.8 activation QAT in second half
        qat_on = epoch > epochs // 2
        for m in sr.modules():
            if isinstance(m, SRConvBNReLU6):
                m.qat_q88 = qat_on

        progress = (epoch - 1) / max(1, epochs - 1)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        sr.train()
        perm = torch.randperm(n_data, device=device)
        tot_l1, tot_p, steps = 0.0, 0.0, 0
        for i in range(0, n_data, batch_size):
            idx = perm[i : i + batch_size]
            y64 = y_all[idx]
            # Random horizontal flip
            flip = torch.rand((y64.shape[0], 1, 1, 1), device=device) < 0.5
            y64 = torch.where(flip, torch.flip(y64, dims=[3]), y64)
            x32 = make_degraded_32(y64)

            pred64 = sr(x32)
            l1 = F.l1_loss(pred64, y64)
            pl = perc_loss(pred64, y64)
            loss = l1 + 0.15 * pl

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sr.parameters(), 1.0)
            optimizer.step()

            global_step += 1
            ema_decay = min(0.995, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, p in zip(ema_sr.parameters(), sr.parameters()):
                    pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                for be, b in zip(ema_sr.buffers(), sr.buffers()):
                    be.copy_(b)

            tot_l1 += l1.item()
            tot_p += pl.item()
            steps += 1

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(f"[SR64] Epoch {epoch:3d}/{epochs} | l1={tot_l1/steps:.4f} | perc={tot_p/steps:.4f} | qat={qat_on} | lr={lr:.5f}", flush=True)

    # Recalibrate BN stats on ema_sr
    ema_sr.train()
    for m in ema_sr.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    with torch.no_grad():
        for _ in range(100):
            idx = torch.randint(0, n_data, (64,), device=device)
            _ = ema_sr(make_degraded_32(y_all[idx]))
    ema_sr.eval()

    torch.save({"model": ema_sr.state_dict(), "channels": 32}, "out/sr64.pt")
    print("Saved out/sr64.pt", flush=True)

    # Generate 64x64 preview using v10 (our highest-sim 32x32 diffusion model)
    ckpt = torch.load("out/persian_unet386_v10.pt", map_location="cpu", weights_only=False)
    unet = TinyUNet386(
        time_dim=64,
        channels=tuple(ckpt["channels"]),
        residual=bool(ckpt["residual"]),
        use_bot_attn=bool(ckpt.get("use_bot_attn", True)),
        attn_dim=int(ckpt.get("attn_dim", 64)),
    ).to(device)
    unet.load_state_dict(ckpt["model"])
    unet.eval()
    imgs32 = ddim_sample(unet, 16, ckpt["alphas_cumprod"], device, steps=DDIM_STEPS, cfg_scale=2.5, target_class=1)
    x32_t = (torch.from_numpy(imgs32).float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(device)
    with torch.no_grad():
        x64_t = ema_sr(x32_t)
    imgs64 = ((x64_t.clamp(-1, 1) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
    save_grid_64(imgs64, "out/v12_pytorch.png", cols=4, scale=2)
    print("Saved 64x64 super-resolved 4x4 grid to out/v12_pytorch.png (512x512, 2x nearest)", flush=True)


if __name__ == "__main__":
    main()
