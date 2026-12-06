"""
PERSIAN386 v23 — 8-Step CFG-Baked Adversarial Rectified Flow Distillation (`PERSIAN.BIN v3`).

What changed vs v20/v22:
  - v20/v22 run 25-step 2nd-order Heun with CFG (~85 U-Net forward passes per cat on 386!).
  - v23 distills the frozen v20/v22 teacher down to **8-step CFG-baked Euler** (`rf_steps=8, solver=0,
    cfg_scale=1.0`) — **~10x fewer NFEs** (6x+ faster on 386 & WASM) AND much lower INT8 cumulative drift!
  - Training combines 3 complementary distillation signals:
      1. **2-Step Trajectory Straightening (Chord Velocity)**: teacher integrates 2 micro-steps with CFG
         along the 8-step shifted schedule; student matches the straight chord `(x_t - x_{t_next}) / dt`.
      2. **Adversarial Rectified Flow (ADD-style)**: student predicts 1-step `x0_hat = x_t - t * v_student`
         decoded to 64x64 RGB, judged by a frozen-ResNet18 `ProjectedDiscriminator` against real Persians.
      3. **NF4-blk36 + INT8 STE QAT** during the final distillation polish so 8-step 386 INT8 matches FP32!

Usage:
  Full MPS run: uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v23_step_distill.py
  CPU dry run : uv run --with torch --with torchvision --with numpy --with pillow python3 experiments/v23_step_distill.py --smoke
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from persian import (
    ADMUNetV3,
    LateESRGAN128,
    ProjectedDiscriminator,
    augment_canonical,
    export_v3_bin,
    load_v20_checkpoint,
    make_shifted_rf_schedule,
    sample_rf_v3,
    save_grid,
    verify_v3_bin,
)


@torch.no_grad()
def teacher_cfg_chord(
    teacher: ADMUNetV3,
    x_t: torch.Tensor,
    t_cur: torch.Tensor,
    t_next: torch.Tensor,
    y_c: torch.Tensor,
    cfg_scale: float = 2.5,
    cfg_tmin: float = 0.15,
    cfg_tmax: float = 0.85,
) -> torch.Tensor:
    """2-microstep Heun-CFG teacher rollout from t_cur -> t_next, returning the straight chord velocity."""
    y_u = torch.full_like(y_c, 2)

    def eval_cfg(x_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
        vc = teacher(x_in, t_in, y_c)
        mask = ((t_in >= cfg_tmin) & (t_in <= cfg_tmax)).view(-1, 1, 1, 1)
        if mask.any() and cfg_scale > 1.0:
            vu = teacher(x_in, t_in, y_u)
            v_cfg = vu + cfg_scale * (vc - vu)
            return torch.where(mask, v_cfg, vc)
        return vc

    dt_half = (0.5 * (t_cur - t_next)).view(-1, 1, 1, 1)
    t_mid = 0.5 * (t_cur + t_next)
    v1 = eval_cfg(x_t, t_cur)
    x_mid = x_t - dt_half * v1
    v2 = eval_cfg(x_mid, t_mid)
    x_end = x_mid - dt_half * v2
    dt_full = (t_cur - t_next).clamp(min=1e-4).view(-1, 1, 1, 1)
    return (x_t - x_end) / dt_full


def load_persian_64(smoke: bool, device: torch.device, num_classes: int = 3):
    if smoke:
        x = torch.randn((8, 3, 64, 64), device=device).clamp(-1.0, 1.0)
        y = torch.ones((8,), dtype=torch.long, device=device)
        return x, y
    p64 = np.load("data_v2/persian_aligned_64.npy")
    x_list = [p64, p64, p64]
    if num_classes >= 8 and os.path.exists("data_v2/persian_coat_labels_64.npy"):
        coats = 3 + np.load("data_v2/persian_coat_labels_64.npy")
        y_list = [np.ones(len(p64), dtype=np.int64), coats, coats]
        if os.path.exists("data_v2/synth_persian_aligned_64.npy"):
            sp = np.load("data_v2/synth_persian_aligned_64.npy")
            sc = 3 + np.load("data_v2/synth_coat_labels_64.npy")
            x_list.extend([sp, sp])
            y_list.extend([np.ones(len(sp), dtype=np.int64), sc])
    else:
        y_list = [np.ones(len(p64), dtype=np.int64)] * 3
        if os.path.exists("data_v2/synth_persian_aligned_64.npy"):
            sp = np.load("data_v2/synth_persian_aligned_64.npy")
            x_list.append(sp)
            y_list.append(np.ones(len(sp), dtype=np.int64))
    arr = np.concatenate(x_list, axis=0)
    y_arr = np.concatenate(y_list, axis=0)
    return torch.from_numpy(arr).float().permute(0, 3, 1, 2) / 127.5 - 1.0, torch.from_numpy(y_arr).long()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-ckpt", default="out/persian_v20.pt")
    ap.add_argument("--esr128-ckpt", default="out/esr128_v21.pt", help="Optional v21 128x128 head to preserve")
    ap.add_argument("--out-bin", default="models/persian_v23.bin")
    ap.add_argument("--out-pt", default="out/persian_v23.pt")
    ap.add_argument("--student-steps", type=int, default=8)
    ap.add_argument("--cfg-scale", type=float, default=2.5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="1-batch CPU dry run")
    args = ap.parse_args()

    device = torch.device("cpu" if args.smoke else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[v23] {args.student_steps}-Step Adversarial RF Distillation on {device} (smoke={args.smoke})", flush=True)

    if args.smoke:
        teacher = ADMUNetV3(channels=(16, 32, 48, 64), num_res=1, gn_groups=8, attn_mask=0b1000).to(device)
    else:
        teacher = load_v20_checkpoint(args.teacher_ckpt, device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(teacher).to(device)
    for p in student.parameters():
        p.requires_grad_(True)
    ema_student = copy.deepcopy(student).to(device)
    proj_d = ProjectedDiscriminator(pretrained=not args.smoke).to(device)

    opt_g = torch.optim.AdamW(student.parameters(), lr=8e-5, weight_decay=1e-4)
    opt_d = torch.optim.AdamW(proj_d.trainable_parameters(), lr=2e-4, betas=(0.5, 0.99))

    x64_all, y64_all = load_persian_64(args.smoke, device, num_classes=teacher.num_classes)
    ts_grid = torch.from_numpy(make_shifted_rf_schedule(args.student_steps, shift=2.0).astype(np.float32)).to(device)
    epochs = 1 if args.smoke else args.epochs
    bs = 4 if args.smoke else args.batch_size
    n_data = x64_all.shape[0]

    for ep in range(1, epochs + 1):
        # Enable NF4-blk36 + INT8 STE QAT in second half of distillation
        student.set_qat(args.smoke or ep > epochs // 2)
        student.train(); proj_d.train()
        perm = torch.randperm(n_data)
        tot_v, tot_g, tot_d = 0.0, 0.0, 0.0

        for step, i in enumerate(range(0, n_data, bs)):
            idx = perm[i : i + bs]
            x0_img = augment_canonical(x64_all[idx].to(device))
            x0 = F.pixel_unshuffle(x0_img, 2)
            b = x0.shape[0]
            y_c = y64_all[idx].to(device)

            # Pick discrete schedule intervals [t_s -> t_{s+1}] from the 8-step grid
            s_idx = torch.randint(0, args.student_steps, (b,), device=device)
            t_cur = ts_grid[s_idx]
            t_next = ts_grid[s_idx + 1]
            t_view = t_cur.view(-1, 1, 1, 1)

            eps = torch.randn_like(x0)
            x_t = (1.0 - t_view) * x0 + t_view * eps

            v_target = teacher_cfg_chord(teacher, x_t, t_cur, t_next, y_c, cfg_scale=args.cfg_scale)

            # 1. Student update: CFG-baked chord MSE + Adversarial Projected-D loss
            v_pred = student(x_t, t_cur, y_c)
            loss_v = F.mse_loss(v_pred, v_target)
            x0_hat = F.pixel_shuffle((x_t - t_view * v_pred).clamp(-1.0, 1.0), 2)
            adv_w = 0.015 if (ep > 2 or args.smoke) else 0.0
            loss_adv = proj_d.g_loss(x0_hat) if adv_w > 0.0 else torch.tensor(0.0, device=device)
            loss = loss_v + adv_w * loss_adv

            opt_g.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt_g.step()

            # 2. Discriminator update every 2 steps reusing detached x0_hat (avoids redundant student forward pass!)
            if step % 2 == 0:
                d_loss = proj_d.d_loss(x0_img, x0_hat.detach())
                opt_d.zero_grad(); d_loss.backward(); opt_d.step()
                tot_d += d_loss.item()

            with torch.no_grad():
                for pe, p in zip(ema_student.parameters(), student.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
            tot_v += loss_v.item(); tot_g += loss_adv.item()
            if args.smoke:
                break

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            denom = max(1, step + 1)
            print(f"[v23] Ep {ep:2d}/{epochs} | v_mse={tot_v/denom:.4f} g_adv={tot_g/denom:.4f} d={tot_d/max(1, (step+2)//2):.4f}", flush=True)

    # Optional v21 LateESRGAN128 attachment if checkpoint exists
    esr128 = None
    if not args.smoke and os.path.exists(args.esr128_ckpt):
        esr128 = LateESRGAN128(c=32, n_res=3).to(device)
        esr128.load_state_dict(torch.load(args.esr128_ckpt, map_location=device, weights_only=False)["esr128"])
        print(f"[v23] Preserved 128x128 ESRGAN head from {args.esr128_ckpt}", flush=True)

    out_bin = os.path.join(tempfile.gettempdir(), "smoke_v23.bin") if args.smoke else args.out_bin
    size_kb = export_v3_bin(
        ema_student, out_bin, rf_steps=args.student_steps, shift=2.0, solver=0, cfg_scale=1.0, cfg_tmin=0.0, cfg_tmax=0.0, esr128=esr128
    )
    info = verify_v3_bin(out_bin)
    print(f"[v23] Verified 8-step CFG-baked binary: {info} ({size_kb} KB)", flush=True)

    if not args.smoke:
        os.makedirs("out", exist_ok=True)
        torch.save(
            {"model": ema_student.state_dict(), "channels": ema_student.channels,
             "num_res": ema_student.num_res, "gn_groups": ema_student.gn_groups,
             "attn_mask": ema_student.attn_mask, "num_classes": ema_student.num_classes},
            args.out_pt,
        )
        ema_student.to(device)
        if esr128 is not None:
            esr128.to(device)
        imgs = sample_rf_v3(ema_student, 16, device, steps=args.student_steps, cfg_scale=1.0, solver="euler", seed=42, esr128=esr128)
        save_grid(imgs, "out/v23_pytorch.png", cols=4, scale=1 if esr128 else 2)
        imgs64 = sample_rf_v3(ema_student, 64, device, steps=args.student_steps, cfg_scale=1.0, solver="euler", seed=42, esr128=esr128)
        save_grid(imgs64, "out/v23_pytorch_64.png", cols=8, scale=1 if esr128 else 2)
    else:
        imgs = sample_rf_v3(ema_student, 2, device, steps=2, cfg_scale=1.0, solver="euler", seed=42)
        assert imgs.shape == (2, 64, 64, 3)
        os.remove(out_bin)
        print("[v23] SMOKE TEST PASSED!", flush=True)


if __name__ == "__main__":
    main()
