"""
Reusable Training Losses & Discriminators (`persian/losses.py`).

Shared across v21 (128x128 ESRGAN), v23 (8-step Adversarial RF Distillation),
v24 (f=4 GAN-VAE + Latent DiT), and v25 (Autoguidance + Streamed Refiner):
  - PatchDiscriminator: Spectral-norm PatchGAN discriminator (supports 64x64 and 128x128)
  - ProjectedDiscriminator: Frozen ResNet18 multi-scale feature pyramid + SN conv heads (for v23 ADD!)
  - VGG19PerceptualLoss: Multi-scale VGG19 perceptual loss (conv1_2, conv2_2, conv3_4, conv4_4)
  - fft_hf_loss: High-frequency FFT amplitude loss (sharpens fur strands & whiskers)
  - rf_logit_normal_loss: Rectified Flow logit-normal + shift + offset noise + input perturbation loss
  - ragan_d_loss / ragan_g_loss / hinge_d_loss / hinge_g_loss: clean adversarial loss helpers
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- Adversarial Losses ----
def ragan_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Relativistic Average GAN discriminator loss (ESRGAN standard)."""
    d_real = F.binary_cross_entropy_with_logits(
        real_logits - fake_logits.mean(dim=0, keepdim=True), torch.ones_like(real_logits)
    )
    d_fake = F.binary_cross_entropy_with_logits(
        fake_logits - real_logits.mean(dim=0, keepdim=True), torch.zeros_like(fake_logits)
    )
    return 0.5 * (d_real + d_fake)


def ragan_g_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Relativistic Average GAN generator loss."""
    g_real = F.binary_cross_entropy_with_logits(
        real_logits.detach() - fake_logits.mean(dim=0, keepdim=True), torch.zeros_like(real_logits)
    )
    g_fake = F.binary_cross_entropy_with_logits(
        fake_logits - real_logits.detach().mean(dim=0, keepdim=True), torch.ones_like(fake_logits)
    )
    return 0.5 * (g_real + g_fake)


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())


def hinge_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


# ---- PatchGAN Discriminator (64x64 or 128x128) ----
class PatchDiscriminator(nn.Module):
    """Spectral-Norm PatchGAN Discriminator supporting both 64x64 (3 downsamples) and 128x128 (4 downsamples)."""

    def __init__(self, in_ch: int = 3, base_ch: int = 64, n_down: int = 3):
        super().__init__()
        sn = nn.utils.spectral_norm
        layers = [
            sn(nn.Conv2d(in_ch, base_ch, 3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        ch = base_ch
        for i in range(n_down):
            next_ch = min(ch * 2, 256) if i > 0 else ch
            layers += [
                sn(nn.Conv2d(ch, next_ch, 4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                sn(nn.Conv2d(next_ch, next_ch, 3, stride=1, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            ch = next_ch
        layers.append(sn(nn.Conv2d(ch, 1, 3, stride=1, padding=1)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---- Frozen-Feature Projected Discriminator (for v23 Adversarial RF Distillation) ----
class ProjectedDiscriminator(nn.Module):
    """
    Lightweight Projected GAN Discriminator (Sauer et al. / ADD-style) using a frozen ResNet18
    feature pyramid (layer1..layer3) with spectral-norm multi-scale conv heads.
    Set `pretrained=False` for offline CPU smoke tests.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision import models

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        rn = models.resnet18(weights=weights)
        self.stem = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool)
        self.layer1 = rn.layer1  # 64ch
        self.layer2 = rn.layer2  # 128ch
        self.layer3 = rn.layer3  # 256ch
        for m in [self.stem, self.layer1, self.layer2, self.layer3]:
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)

        sn = nn.utils.spectral_norm
        self.head1 = nn.Sequential(
            sn(nn.Conv2d(64, 64, 3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(64, 1, 3, padding=1)),
        )
        self.head2 = nn.Sequential(
            sn(nn.Conv2d(128, 128, 3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(128, 1, 3, padding=1)),
        )
        self.head3 = nn.Sequential(
            sn(nn.Conv2d(256, 128, 3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(128, 1, 3, padding=1)),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        # Always keep frozen ResNet18 backbone in eval mode (BN stats fixed!)
        for m in [self.stem, self.layer1, self.layer2, self.layer3]:
            m.eval()
        return self

    def trainable_parameters(self):
        return list(self.head1.parameters()) + list(self.head2.parameters()) + list(self.head3.parameters())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.shape[-1] < 128:
            x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
        xn = ((x + 1.0) * 0.5 - self.mean) / self.std
        f0 = self.stem(xn)
        f1 = self.layer1(f0)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return self.head1(f1), self.head2(f2), self.head3(f3)

    def d_loss(self, real_img: torch.Tensor, fake_img: torch.Tensor) -> torch.Tensor:
        r_outs = self.forward(real_img)
        f_outs = self.forward(fake_img.detach())
        return sum(hinge_d_loss(r, f) for r, f in zip(r_outs, f_outs)) / 3.0

    def g_loss(self, fake_img: torch.Tensor) -> torch.Tensor:
        f_outs = self.forward(fake_img)
        return sum(hinge_g_loss(f) for f in f_outs) / 3.0


# ---- Multi-Scale VGG19 Perceptual Loss ----
class VGG19PerceptualLoss(nn.Module):
    """Multi-scale VGG19 perceptual loss (conv1_2, conv2_2, conv3_4, conv4_4)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision import models

        weights = models.VGG19_Weights.DEFAULT if pretrained else None
        vgg = models.vgg19(weights=weights).features.eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.s1 = vgg[:4]
        self.s2 = vgg[4:9]
        self.s3 = vgg[9:18]
        self.s4 = vgg[18:27]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return ((x + 1.0) * 0.5 - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        xp, xt = self._norm(pred), self._norm(target)
        p1, t1 = self.s1(xp), self.s1(xt)
        p2, t2 = self.s2(p1), self.s2(t1)
        p3, t3 = self.s3(p2), self.s3(t2)
        p4, t4 = self.s4(p3), self.s4(t3)
        return (
            0.15 * F.l1_loss(p1, t1)
            + 0.25 * F.l1_loss(p2, t2)
            + 0.35 * F.l1_loss(p3, t3)
            + 0.25 * F.l1_loss(p4, t4)
        )


# ---- High-Frequency FFT Loss ----
def fft_hf_loss(pred: torch.Tensor, target: torch.Tensor, hf_boost: float = 1.0) -> torch.Tensor:
    """High-frequency FFT amplitude L1 loss to sharpen fur strands and whiskers."""
    fp = torch.fft.rfft2(pred.float(), norm="ortho").abs()
    ft = torch.fft.rfft2(target.float(), norm="ortho").abs()
    if hf_boost == 1.0:
        return F.l1_loss(fp, ft)
    h, w = fp.shape[-2], fp.shape[-1]
    fy = torch.fft.fftfreq(h, device=pred.device).abs().view(1, 1, h, 1)
    fx = torch.fft.rfftfreq((w - 1) * 2, device=pred.device).abs().view(1, 1, 1, w)
    rad = torch.sqrt(fx * fx + fy * fy) / 0.7071
    weight = 1.0 + (hf_boost - 1.0) * rad
    return (weight * (fp - ft).abs()).mean()


# ---- Rectified Flow Logit-Normal Loss + IP + Offset Noise ----
def rf_logit_normal_loss(
    model: nn.Module,
    x0: torch.Tensor,
    y: torch.Tensor,
    shift: float = 2.0,
    cfg_drop_prob: float = 0.15,
    uncond_id: int = 2,
    offset_noise: float = 0.04,
    ip_noise: float = 0.04,
    t_mean: float = 0.0,
    t_std: float = 1.0,
) -> torch.Tensor:
    """
    SD3-style Logit-Normal Rectified Flow loss:
      - x_t = (1-t)*x0 + t*(eps + ip_noise*delta)
      - v_target = eps - x0 (clean target; IP noise cures train-inference INT8 drift)
      - Offset noise unlocks deep black/white Persian coats.
    """
    b = x0.shape[0]
    device = x0.device
    y_in = y.clone()
    if cfg_drop_prob > 0.0:
        y_in[torch.rand(b, device=device) < cfg_drop_prob] = uncond_id

    u = torch.sigmoid(torch.randn((b,), device=device) * t_std + t_mean)
    t = ((shift * u) / (1.0 + (shift - 1.0) * u)).clamp(0.001, 0.999)
    t_view = t.view(-1, 1, 1, 1)

    eps = torch.randn_like(x0)
    if offset_noise > 0.0:
        eps = eps + offset_noise * torch.randn((b, x0.shape[1], 1, 1), device=device)
    eps_in = eps + ip_noise * torch.randn_like(x0) if ip_noise > 0.0 else eps

    x_t = (1.0 - t_view) * x0 + t_view * eps_in
    v_target = eps - x0
    v_pred = model(x_t, t, y_in)
    return F.mse_loss(v_pred, v_target)
