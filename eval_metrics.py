# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "pillow",
#   "torch",
#   "torchvision",
#   "transformers",
#   "huggingface-hub",
# ]
# ///
"""
Objective perceptual quality evaluator for PERSIAN386 iterations.

Legacy metrics (preserved verbatim for v1-v18 continuity):
  - persian_fid / c_int8_fid: 16-sample ResNet18 Frechet distance vs Oxford real Persians
  - persian_sim / c_int8_sim: 16-sample ResNet18 cosine similarity to real Persian centroid (0-100%)

Upgraded v2 metrics (per #156 & #153):
  - fid64 / sim64: Low-variance 64-sample (8x8 grid) ResNet18 FID/Sim when 64-tile grids exist
  - aligned_fid / aligned_sim (and aligned_fid64 / aligned_sim64): ResNet18 FID/Sim vs canonical
    eye-nose aligned Persians (data_v2/persian_aligned_{64,128}.npy)
  - vit_persian: Mean P(Persian) (0-100%) from dima806/cat_breed_image_detection ViT-B/16
  - lap_var: Discrete 3x3 Laplacian variance on grayscale [0,1] (HF fur/whisker sharpness)
  - ratio_2x2: Across-2x2 / within-2x2 gradient ratio (1.00 = isotropic, >1.15 = nearest2x staircase)
  - contrast_std: Pixel standard deviation in [0,1] (real Persian ref ~0.246; detects contrast collapse)
  - diversity: Mean pairwise cosine distance (%) in ResNet18 feature space: 100 * (1 - mean_{i!=j} cos(e_i, e_j))

Usage:
  uv run eval_metrics.py                       # evaluate all iterations in metrics.json
  uv run eval_metrics.py --write               # evaluate and update metrics.json
  uv run eval_metrics.py --only v17,v19        # evaluate specific iteration(s)
  uv run eval_metrics.py --grid out/v19_64.png --cols 8 --rows 8 --res 64
  uv run eval_metrics.py --npy out/samples64.npy --res 64
"""
import argparse
import hashlib
import json
import os
import sys
from typing import Optional

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms


VIT_MODEL_ID = "dima806/cat_breed_image_detection"
REF_CACHE_PATH = os.path.join("data_v2", ".eval_ref_cache.npz")


def extract_tiles(
    grid_path: str,
    cols: int = 4,
    rows: int = 4,
    native_64: bool = False,
    target_sz: Optional[int] = None,
) -> list[Image.Image]:
    im = Image.open(grid_path).convert("RGB")
    w, h = im.size
    tw, th = w // cols, h // rows
    if target_sz is None:
        target_sz = 64 if native_64 else 32
    tiles = []
    for r in range(rows):
        for c in range(cols):
            tile = im.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th))
            if tile.size != (target_sz, target_sz):
                tile = tile.resize((target_sz, target_sz), Image.Resampling.NEAREST)
            tiles.append(tile)
    return tiles


@torch.no_grad()
def get_features(pil_imgs: list[Image.Image], backbone: nn.Module, device: torch.device) -> np.ndarray:
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    xs = torch.stack([tf(im) for im in pil_imgs], dim=0)
    feats = []
    for i in range(0, len(xs), 64):
        f = backbone(xs[i : i + 64].to(device))
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def compute_diversity(feats: np.ndarray) -> float:
    """Mean pairwise cosine distance (%) in ResNet18 feature space: 100 * (1 - mean_{i!=j} cos(e_i, e_j))."""
    n = feats.shape[0]
    if n < 2:
        return 0.0
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    u = feats / norms
    sim_mat = u @ u.T
    off_diag = float(sim_mat.sum() - np.trace(sim_mat))
    mean_cos = off_diag / (n * (n - 1))
    return round(max(0.0, 100.0 * (1.0 - mean_cos)), 2)


def compute_ref_stats(feats: np.ndarray) -> dict[str, np.ndarray]:
    mu = feats.mean(axis=0)
    cov = np.cov(feats, rowvar=False)
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    centroid = (feats / norms).mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
    div = compute_diversity(feats)
    return {"feats": feats, "mu": mu, "cov": cov, "centroid": centroid, "diversity": np.array(div, dtype=np.float32)}


def load_ref_stats_cached(npy_path: str, backbone: nn.Module, device: torch.device) -> Optional[dict[str, np.ndarray]]:
    if not os.path.exists(npy_path):
        return None
    st = os.stat(npy_path)
    key = hashlib.md5(f"{os.path.abspath(npy_path)}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:12]
    cache_file = f"{REF_CACHE_PATH}.{key}.npz"
    if os.path.exists(cache_file):
        try:
            d = np.load(cache_file)
            if "diversity" in d:
                return {"mu": d["mu"], "cov": d["cov"], "centroid": d["centroid"], "diversity": d["diversity"]}
        except Exception:
            pass
    arr = np.load(npy_path)
    imgs = [Image.fromarray(a) for a in arr]
    feats = get_features(imgs, backbone, device)
    stats = compute_ref_stats(feats)
    if os.path.isdir(os.path.dirname(REF_CACHE_PATH)):
        try:
            np.savez_compressed(
                cache_file,
                mu=stats["mu"],
                cov=stats["cov"],
                centroid=stats["centroid"],
                diversity=stats["diversity"],
            )
        except Exception:
            pass
    return {"mu": stats["mu"], "cov": stats["cov"], "centroid": stats["centroid"], "diversity": stats["diversity"]}


def frechet_distance(mu1, cov1, mu2, cov2, eps=1e-4) -> float:
    diff = mu1 - mu2
    # Symmetrize & regularize covariance for numerical stability on small N
    c1 = 0.5 * (cov1 + cov1.T) + eps * np.eye(cov1.shape[0])
    c2 = 0.5 * (cov2 + cov2.T) + eps * np.eye(cov2.shape[0])
    # Matrix sqrt via eigendecomposition of c1^(1/2) c2 c1^(1/2)
    vals1, vecs1 = np.linalg.eigh(c1)
    vals1 = np.clip(vals1, 0.0, None)
    sqrt_c1 = (vecs1 * np.sqrt(vals1)) @ vecs1.T
    prod = sqrt_c1 @ c2 @ sqrt_c1
    prod = 0.5 * (prod + prod.T)
    vals_p = np.linalg.eigvalsh(prod)
    vals_p = np.clip(vals_p, 0.0, None)
    tr_covmean = float(np.sum(np.sqrt(vals_p)))
    fid = float(diff @ diff + np.trace(c1) + np.trace(c2) - 2.0 * tr_covmean)
    return max(0.0, fid)


def eval_features_against_ref(feats: np.ndarray, ref: dict[str, np.ndarray]) -> tuple[float, float]:
    mu = feats.mean(axis=0)
    cov = np.cov(feats, rowvar=False)
    fid = frechet_distance(ref["mu"], ref["cov"], mu, cov)
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    sims = (feats / norms) @ ref["centroid"]
    sim_pct = float(sims.mean() * 100.0)
    return round(fid, 2), round(sim_pct, 2)


def eval_grid(
    grid_path: str,
    real_feats: np.ndarray,
    real_mu: np.ndarray,
    real_cov: np.ndarray,
    real_centroid: np.ndarray,
    backbone,
    device,
    native_64: bool = False,
):
    """Legacy API preserved verbatim for backwards compatibility."""
    tiles = extract_tiles(grid_path, native_64=native_64)
    feats = get_features(tiles, backbone, device)
    ref = {"mu": real_mu, "cov": real_cov, "centroid": real_centroid}
    return eval_features_against_ref(feats, ref)


def compute_pixel_metrics(pil_imgs: list[Image.Image]) -> dict[str, float]:
    """Compute HF Laplacian variance, 2x2 staircase ratio, and contrast stats on [0,1] RGB tiles."""
    arr = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in pil_imgs], axis=0)
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    lap = (
        -4.0 * gray[:, 1:-1, 1:-1]
        + gray[:, :-2, 1:-1]
        + gray[:, 2:, 1:-1]
        + gray[:, 1:-1, :-2]
        + gray[:, 1:-1, 2:]
    )
    lap_var = float(lap.var())

    dx = np.abs(arr[:, :, 1:, :] - arr[:, :, :-1, :])
    dy = np.abs(arr[:, 1:, :, :] - arr[:, :-1, :, :])
    within = 0.5 * (float(dx[:, :, 0::2, :].mean()) + float(dy[:, 0::2, :, :].mean()))
    across = 0.5 * (float(dx[:, :, 1::2, :].mean()) + float(dy[:, 1::2, :, :].mean()))
    ratio_2x2 = float(across / (within + 1e-8))

    contrast_std = float(arr.std())
    p5 = float(np.percentile(arr, 5))
    p95 = float(np.percentile(arr, 95))
    return {
        "lap_var": round(lap_var, 5),
        "ratio_2x2": round(ratio_2x2, 3),
        "contrast_std": round(contrast_std, 4),
        "contrast_p5": round(p5, 3),
        "contrast_p95": round(p95, 3),
    }


class VitPersianScorer:
    """Lazy-loaded ViT-B/16 cat breed classifier for P(Persian) evaluation."""

    def __init__(self, device: torch.device):
        self.device = device
        self.model = None
        self.processor = None
        self.persian_idx = 31
        self.available = False
        try:
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self.processor = AutoImageProcessor.from_pretrained(VIT_MODEL_ID)
            self.model = AutoModelForImageClassification.from_pretrained(VIT_MODEL_ID).to(device).eval()
            l2i = self.model.config.label2id
            for k, v in l2i.items():
                if k.lower() == "persian":
                    self.persian_idx = int(v)
                    break
            self.available = True
        except Exception as e:
            print(f"[eval_metrics] ViT breed scorer unavailable ({e}); skipping vit_persian.", file=sys.stderr)

    @torch.no_grad()
    def score(self, pil_imgs: list[Image.Image], batch_size: int = 32) -> Optional[float]:
        if not self.available or not pil_imgs:
            return None
        probs = []
        for i in range(0, len(pil_imgs), batch_size):
            batch = pil_imgs[i : i + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            logits = self.model(**inputs).logits
            p = torch.softmax(logits.float(), dim=-1)[:, self.persian_idx]
            probs.append(p.cpu().numpy())
        all_p = np.concatenate(probs, axis=0)
        return round(float(all_p.mean() * 100.0), 2)


def eval_images_full(
    pil_imgs: list[Image.Image],
    backbone: nn.Module,
    device: torch.device,
    legacy_ref: dict[str, np.ndarray],
    aligned_ref: Optional[dict[str, np.ndarray]] = None,
    vit_scorer: Optional[VitPersianScorer] = None,
) -> dict[str, float]:
    feats = get_features(pil_imgs, backbone, device)
    fid, sim = eval_features_against_ref(feats, legacy_ref)
    div = compute_diversity(feats)
    out: dict[str, float] = {"fid": fid, "sim": sim, "diversity": div, "n": len(pil_imgs)}
    if aligned_ref is not None:
        afid, asim = eval_features_against_ref(feats, aligned_ref)
        out["aligned_fid"] = afid
        out["aligned_sim"] = asim
    pix = compute_pixel_metrics(pil_imgs)
    out.update(pix)
    if vit_scorer is not None and vit_scorer.available:
        vp = vit_scorer.score(pil_imgs)
        if vp is not None:
            out["vit_persian"] = vp
    return out


def build_references(backbone: nn.Module, device: torch.device) -> dict[str, Optional[dict[str, np.ndarray]]]:
    refs: dict[str, Optional[dict[str, np.ndarray]]] = {}
    # Legacy references (exact same computation as v1-v18)
    real32 = np.load("data/persian_32.npy")
    f32 = get_features([Image.fromarray(a) for a in real32], backbone, device)
    refs["legacy_32"] = compute_ref_stats(f32)

    if os.path.exists("data/persian_faces_64.npy"):
        r64 = np.load("data/persian_faces_64.npy")
        f64 = get_features([Image.fromarray(a) for a in r64], backbone, device)
        refs["legacy_64"] = compute_ref_stats(f64)
    else:
        refs["legacy_64"] = refs["legacy_32"]

    # Canonical eye-nose aligned references (data_v2/)
    refs["aligned_64"] = load_ref_stats_cached("data_v2/persian_aligned_64.npy", backbone, device)
    refs["aligned_128"] = load_ref_stats_cached("data_v2/persian_aligned_128.npy", backbone, device)
    return refs


def parse_args():
    p = argparse.ArgumentParser(description="PERSIAN386 perceptual & sharpness evaluator")
    p.add_argument("--write", action="store_true", help="Write updated metrics to metrics.json")
    p.add_argument("--no-vit", action="store_true", help="Skip ViT P(Persian) breed scoring")
    p.add_argument("--only", type=str, default=None, help="Comma-separated iteration IDs to evaluate (e.g. v17,v19)")
    p.add_argument("--grid", type=str, default=None, help="Evaluate a standalone grid PNG (4x4, 8x8, etc.)")
    p.add_argument("--npy", type=str, default=None, help="Evaluate a standalone (N,H,W,3) uint8 .npy file")
    p.add_argument("--cols", type=int, default=4, help="Grid columns for --grid (use 8 for 64-sample grid)")
    p.add_argument("--rows", type=int, default=4, help="Grid rows for --grid (use 8 for 64-sample grid)")
    p.add_argument("--res", type=int, default=64, choices=[32, 64, 128], help="Tile resolution for --grid/--npy")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    weights = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=weights)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    refs = build_references(backbone, device)
    vit_scorer = None if args.no_vit else VitPersianScorer(device)

    # Standalone single-grid or .npy evaluation mode
    if args.grid or args.npy:
        if args.grid:
            tiles = extract_tiles(args.grid, cols=args.cols, rows=args.rows, target_sz=args.res)
            src_label = f"{args.grid} ({args.cols}x{args.rows}={len(tiles)} @ {args.res}px)"
        else:
            arr = np.load(args.npy)
            tiles = [Image.fromarray(a) for a in arr]
            src_label = f"{args.npy} (N={len(tiles)} @ {arr.shape[1]}x{arr.shape[2]})"

        legacy_ref = refs["legacy_32"] if args.res == 32 else refs["legacy_64"]
        aligned_ref = refs["aligned_128"] if (args.res == 128 and refs["aligned_128"] is not None) else refs["aligned_64"]
        res = eval_images_full(tiles, backbone, device, legacy_ref, aligned_ref, vit_scorer)
        print(f"=== {src_label} ===")
        print(json.dumps(res, indent=2))
        return

    with open("metrics.json", "r") as f:
        data = json.load(f)

    ref_div = {}
    for rkey in ("legacy_32", "legacy_64", "aligned_64", "aligned_128"):
        rstat = refs.get(rkey)
        if rstat is not None and "diversity" in rstat:
            ref_div[rkey] = round(float(rstat["diversity"]), 2)
    if ref_div:
        data["real_ref_diversity"] = ref_div
        print(f"Real Persian reference diversity (%): {ref_div}")

    only_ids = set(x.strip() for x in args.only.split(",")) if args.only else None

    for it in data["iterations"]:
        if only_ids is not None and it["id"] not in only_ids:
            continue

        res_px = it.get("resolution")
        if res_px is None:
            title = it.get("title", "")
            if "128x128" in title:
                res_px = 128
            elif "64x64" in title:
                res_px = 64
            else:
                res_px = 32
        is_64_or_more = res_px >= 64
        legacy_ref = refs["legacy_64"] if is_64_or_more else refs["legacy_32"]
        aligned_ref = refs["aligned_128"] if (res_px == 128 and refs["aligned_128"] is not None) else (refs["aligned_64"] if is_64_or_more else None)

        pt_img = it.get("pytorch_img")
        c_img = it.get("c_int8_img")

        if pt_img and os.path.exists(pt_img):
            tiles = extract_tiles(pt_img, cols=4, rows=4, target_sz=res_px)
            m = eval_images_full(tiles, backbone, device, legacy_ref, aligned_ref, vit_scorer)
            it["persian_fid"] = m["fid"]
            it["persian_sim"] = m["sim"]
            it["pt_diversity"] = m["diversity"]
            it["pt_lap_var"] = m["lap_var"]
            it["pt_2x2_ratio"] = m["ratio_2x2"]
            it["pt_contrast_std"] = m["contrast_std"]
            if "vit_persian" in m:
                it["pt_vit_persian"] = m["vit_persian"]
            if "aligned_fid" in m:
                it["pt_aligned_fid"] = m["aligned_fid"]
                it["pt_aligned_sim"] = m["aligned_sim"]

        if c_img and os.path.exists(c_img):
            tiles = extract_tiles(c_img, cols=4, rows=4, target_sz=res_px)
            m = eval_images_full(tiles, backbone, device, legacy_ref, aligned_ref, vit_scorer)
            it["c_int8_fid"] = m["fid"]
            it["c_int8_sim"] = m["sim"]
            it["c_int8_diversity"] = m["diversity"]
            it["c_int8_lap_var"] = m["lap_var"]
            it["c_int8_2x2_ratio"] = m["ratio_2x2"]
            it["c_int8_contrast_std"] = m["contrast_std"]
            if "vit_persian" in m:
                it["c_int8_vit_persian"] = m["vit_persian"]
            if "aligned_fid" in m:
                it["c_int8_aligned_fid"] = m["aligned_fid"]
                it["c_int8_aligned_sim"] = m["aligned_sim"]

        # Optional 64-sample (8x8 grid) low-variance evaluation
        pt_img_64 = it.get("pytorch_img_64")
        if pt_img_64 and os.path.exists(pt_img_64):
            tiles64 = extract_tiles(pt_img_64, cols=8, rows=8, target_sz=res_px)
            m64 = eval_images_full(tiles64, backbone, device, legacy_ref, aligned_ref, vit_scorer)
            it["pt_fid64"] = m64["fid"]
            it["pt_sim64"] = m64["sim"]
            it["pt_diversity64"] = m64["diversity"]
            if "aligned_fid" in m64:
                it["pt_aligned_fid64"] = m64["aligned_fid"]
                it["pt_aligned_sim64"] = m64["aligned_sim"]
            if "vit_persian" in m64:
                it["pt_vit_persian64"] = m64["vit_persian"]

        c_img_64 = it.get("c_int8_img_64")
        if c_img_64 and os.path.exists(c_img_64):
            tiles64 = extract_tiles(c_img_64, cols=8, rows=8, target_sz=res_px)
            m64 = eval_images_full(tiles64, backbone, device, legacy_ref, aligned_ref, vit_scorer)
            it["c_int8_fid64"] = m64["fid"]
            it["c_int8_sim64"] = m64["sim"]
            it["c_int8_diversity64"] = m64["diversity"]
            if "aligned_fid" in m64:
                it["c_int8_aligned_fid64"] = m64["aligned_fid"]
                it["c_int8_aligned_sim64"] = m64["aligned_sim"]
            if "vit_persian" in m64:
                it["c_int8_vit_persian64"] = m64["vit_persian"]

        extra_pt = f"div={it.get('pt_diversity')}% vit={it.get('pt_vit_persian')}% lap={it.get('pt_lap_var')} std={it.get('pt_contrast_std')}"
        extra_c = f"div={it.get('c_int8_diversity')}% vit={it.get('c_int8_vit_persian')}% lap={it.get('c_int8_lap_var')} std={it.get('c_int8_contrast_std')}"
        if "pt_aligned_fid" in it:
            extra_pt += f" afid={it['pt_aligned_fid']}"
        if "c_int8_aligned_fid" in it:
            extra_c += f" afid={it['c_int8_aligned_fid']}"
        if "pt_fid64" in it:
            extra_pt += f" fid64={it['pt_fid64']}/sim64={it['pt_sim64']}%/div64={it.get('pt_diversity64')}%"
        if "c_int8_fid64" in it:
            extra_c += f" fid64={it['c_int8_fid64']}/sim64={it['c_int8_sim64']}%/div64={it.get('c_int8_diversity64')}%"
        print(
            f"{it['id']:3s}: pt_fid={it.get('persian_fid')} pt_sim={it.get('persian_sim')}% ({extra_pt}) | "
            f"c_fid={it.get('c_int8_fid')} c_sim={it.get('c_int8_sim')}% ({extra_c})"
        )

    if args.write:
        with open("metrics.json", "w") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        print("Updated metrics.json with perceptual & sharpness metrics.")


if __name__ == "__main__":
    main()
