# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "ai-edge-litert",
#   "datasets",
#   "huggingface-hub",
#   "numpy",
#   "opencv-python-headless",
#   "pillow",
#   "torch",
#   "torchvision",
#   "transformers",
# ]
# ///
"""
PERSIAN386 v2 Data Pipeline:
Builds a 10x larger, ViT-purified, canonically eye-nose aligned cat & Persian dataset in data_v2/.

Pipeline:
  1. Loads 6 ungated HF datasets:
       - timm/oxford-iiit-pet (cached): 200 Persians + 2,171 other cats
       - Rekzi/cat-breeds (cat_breeds_4.zip): 1,000 Persians + 3,000 other cats
       - Woleek/imagemeow (train+validation): 922 Persians + 9,994 other cats
       - navhci/cat-breed-class (all splits): ~526 Persians + ~1,301 other cats
       - huggan/AFHQv2 (cached): 5,653 studio 512px cat faces
       - cvdl/catfaces: 29,842 native 64px cat faces
  2. Two-stage CatFLW 48-landmark detector (hugocornellier/cat-face-landmarks via LiteRT Metal GPU):
       - Locks image-left eye -> (0.35S, 0.47S), image-right eye -> (0.65S, 0.47S), nose -> (0.50S, 0.62S)
       - Similarity warp (cv2.estimateAffinePartial2D, no shear)
       - Auto-rejects side profiles (|nose_x| > 0.28 or iod/lm_h < 0.22), >35 deg roll,
         clipped faces (<88% in-bounds coverage), and tiny faces (iod < 11px for 64px; iod < 26px for 128px)
  3. ViT-B/16 Persian Purifier (dima806/cat_breed_image_detection on MPS):
       - Labeled Persians gated at P(Persian) >= 0.70 (purges shorthair/non-Persian noise)
       - Unlabeled / generic cats (AFHQv2, cvdl/catfaces, generic imagemeow) mined at P(Persian) >= 0.85
  4. 64-bit DCT pHash deduplication (including horizontal flips), keeping highest-resolution copy
  5. Outputs:
       - data_v2/persian_aligned_64.npy   (N_p64, 64, 64, 3) uint8
       - data_v2/persian_aligned_128.npy  (N_p128, 128, 128, 3) uint8  [native high-res iod >= 26]
       - data_v2/cats_aligned_64.npy      (N_c64, 64, 64, 3) uint8
       - data_v2/cats_aligned_128.npy     (N_c128, 128, 128, 3) uint8 [native high-res iod >= 26]
       - data_v2/persian_aligned_grid.png (8x8 contact sheet of purified aligned Persians)
       - data_v2/persian_mined_grid.png   (8x4 contact sheet of ViT-mined Persians from AFHQv2/catfaces)
       - data_v2/cats_aligned_grid.png    (8x4 contact sheet of aligned general cats)
       - data_v2/stats.json               (full pipeline audit)

Usage:
  uv run prepare_data_v2.py
"""
import io
import json
import math
import os
import time
import zipfile
from collections import Counter
from typing import Iterator, Optional

import cv2
import numpy as np
from PIL import Image, ImageFile
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoImageProcessor, AutoModelForImageClassification
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.cpu_options import CpuOptions
from ai_edge_litert.hardware_accelerator import HardwareAccelerator
from ai_edge_litert.options import Options

ImageFile.LOAD_TRUNCATED_IMAGES = True

OUT_DIR = "data_v2"
CACHE_DIR = os.path.join(OUT_DIR, "_cache")

# CatFLW 48-landmark indices (verified live: anatomical right_eye is image-left, left_eye is image-right)
IMG_LEFT_EYE = [3, 4, 5, 6, 7, 36, 37, 38]
IMG_RIGHT_EYE = [1, 8, 9, 10, 11, 39, 40, 41]
NOSE = [12, 13, 14, 15, 32, 33, 34, 35, 42, 43, 44, 45]

# Canonical eye-nose coordinates (fraction of S): locks eyes/nose while keeping ear tips cleanly inside frame
CANON_EYE_L = (0.35, 0.47)
CANON_EYE_R = (0.65, 0.47)
CANON_NOSE = (0.50, 0.62)

# Quality & resolution thresholds
MAX_ROLL_DEG = 35.0
MAX_NOSE_X = 0.28
MIN_NOSE_Y = 0.20
MAX_NOSE_Y = 0.95
MIN_IOD_TO_H = 0.22
MIN_INBOUNDS_FRAC = 0.88
MIN_IOD_64 = 11.0
MIN_IOD_128 = 26.0

# ViT Persian purifier thresholds
VIT_MODEL_ID = "dima806/cat_breed_image_detection"
VIT_LABELED_THRESH = 0.70
VIT_MINED_THRESH = 0.85

# pHash dedup thresholds (64-bit DCT pHash Hamming distance)
PHASH_DIST_PERSIAN = 6
PHASH_DIST_CATS = 5

# Generic Woleek/imagemeow labels eligible for high-confidence (>=0.85) Persian mining
IMAGEMEOW_MINE_LABELS = {"cat", "domestic cat", "kitty", "native cat", "tom", "angora"}


class CatFaceAligner:
    """Two-stage CatFLW 48-landmark localizer + canonical similarity warper."""

    def __init__(self):
        loc_path = hf_hub_download("hugocornellier/cat-face-landmarks", "cat_face_localizer.tflite")
        lm_path = hf_hub_download("hugocornellier/cat-face-landmarks", "cat_face_landmarks_full.tflite")
        opts = Options(
            HardwareAccelerator.GPU | HardwareAccelerator.CPU,
            cpu_options=CpuOptions(num_threads=os.cpu_count() or 8),
        )
        self.m_loc = CompiledModel.from_file(loc_path, options=opts)
        self.m_lm = CompiledModel.from_file(lm_path, options=opts)
        self.li, self.lo = self.m_loc.create_input_buffers(0), self.m_loc.create_output_buffers(0)
        self.mi, self.mo = self.m_lm.create_input_buffers(0), self.m_lm.create_output_buffers(0)

        # Precompute 7x7 in-bounds check grid in canonical 64x64 space
        gx, gy = np.meshgrid(np.linspace(2.0, 61.0, 7), np.linspace(2.0, 61.0, 7))
        self.check_grid_64 = np.stack([gx.ravel(), gy.ravel(), np.ones(49)], axis=0).astype(np.float32)

        self.dst_64 = np.array(
            [
                [CANON_EYE_L[0] * 64.0, CANON_EYE_L[1] * 64.0],
                [CANON_EYE_R[0] * 64.0, CANON_EYE_R[1] * 64.0],
                [CANON_NOSE[0] * 64.0, CANON_NOSE[1] * 64.0],
            ],
            dtype=np.float32,
        )
        self.dst_128 = self.dst_64 * 2.0

    def align(
        self,
        im: Image.Image,
        is_tight_crop: bool = False,
        want_128: bool = True,
    ) -> tuple[Optional[dict], str]:
        try:
            im = im.convert("RGB")
        except Exception:
            return None, "decode_err"

        w, h = im.size
        if w < 40 or h < 40:
            return None, "too_small"

        # Stage 1: Face localizer (224x224 letterbox)
        scale = min(224.0 / w, 224.0 / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        px, py = (224 - nw) // 2, (224 - nh) // 2
        canvas = Image.new("RGB", (224, 224), (0, 0, 0))
        canvas.paste(im.resize((nw, nh), Image.Resampling.BILINEAR), (px, py))
        arr_lb = np.asarray(canvas, dtype=np.float32) * (1.0 / 255.0)
        self.li[0].write(arr_lb[None])
        self.m_loc.run_by_index(0, self.li, self.lo)
        b = np.clip(self.lo[0].read(4, np.float32), 0.0, 1.0) * 224.0
        b[[0, 2]] = (b[[0, 2]] - px) / scale
        b[[1, 3]] = (b[[1, 3]] - py) / scale
        x1, x2 = float(np.clip(min(b[0], b[2]), 0, w)), float(np.clip(max(b[0], b[2]), 0, w))
        y1, y2 = float(np.clip(min(b[1], b[3]), 0, h)), float(np.clip(max(b[1], b[3]), 0, h))
        bw, bh = x2 - x1, y2 - y1

        if bw < 20 or bh < 20:
            if is_tight_crop:
                x1, y1, x2, y2 = 0.0, 0.0, float(w), float(h)
                bw, bh = float(w), float(h)
            else:
                return None, "tiny_bbox"

        # Stage 2: 48-landmark regressor on bbox + 0.10 margin
        cx1 = max(0.0, x1 - 0.10 * bw)
        cy1 = max(0.0, y1 - 0.10 * bh)
        cx2 = min(float(w), x2 + 0.10 * bw)
        cy2 = min(float(h), y2 + 0.10 * bh)
        if cx2 - cx1 < 16 or cy2 - cy1 < 16:
            return None, "tiny_crop"

        crop = im.crop((cx1, cy1, cx2, cy2)).resize((384, 384), Image.Resampling.BILINEAR)
        arr_lm = np.asarray(crop, dtype=np.float32) * (1.0 / 255.0)
        self.mi[0].write(arr_lm[None])
        self.m_lm.run_by_index(0, self.mi, self.mo)
        pts = np.clip(self.mo[0].read(96, np.float32), 0.0, 1.0).reshape(48, 2)
        pts[:, 0] = cx1 + pts[:, 0] * (cx2 - cx1)
        pts[:, 1] = cy1 + pts[:, 1] * (cy2 - cy1)

        eL = pts[IMG_LEFT_EYE].mean(axis=0)
        eR = pts[IMG_RIGHT_EYE].mean(axis=0)
        no = pts[NOSE].mean(axis=0)

        dx, dy = float(eR[0] - eL[0]), float(eR[1] - eL[1])
        if dx <= 0.0:
            return None, "inverted_eyes"
        iod = math.hypot(dx, dy)
        if iod < MIN_IOD_64:
            return None, "tiny_iod"

        roll = abs(math.degrees(math.atan2(dy, dx)))
        if roll > MAX_ROLL_DEG:
            return None, "roll"

        u = np.array([dx / iod, dy / iod], dtype=np.float32)
        v = np.array([-u[1], u[0]], dtype=np.float32)
        mid = 0.5 * (eL + eR)
        nose_x = float(np.dot(no - mid, u) / iod)
        nose_y = float(np.dot(no - mid, v) / iod)

        if abs(nose_x) > MAX_NOSE_X:
            return None, "yaw"
        if nose_y < MIN_NOSE_Y or nose_y > MAX_NOSE_Y:
            return None, "pitch"

        lm_h = float(pts[:, 1].max() - pts[:, 1].min())
        if iod / max(lm_h, 1.0) < MIN_IOD_TO_H:
            return None, "profile"

        src = np.stack([eL, eR, no], axis=0).astype(np.float32)
        M64, _ = cv2.estimateAffinePartial2D(src, self.dst_64)
        if M64 is None:
            return None, "affine_fail"

        # Verify in-bounds coverage (rejects half-cropped / mirrored-border artifacts)
        invM = cv2.invertAffineTransform(M64)
        orig_g = invM @ self.check_grid_64
        inb = (orig_g[0] >= 0.0) & (orig_g[0] < w) & (orig_g[1] >= 0.0) & (orig_g[1] < h)
        if float(inb.mean()) < MIN_INBOUNDS_FRAC:
            return None, "oob"

        rgb = np.asarray(im, dtype=np.uint8)
        interp64 = cv2.INTER_AREA if iod > (CANON_EYE_R[0] - CANON_EYE_L[0]) * 64.0 else cv2.INTER_CUBIC
        img64 = cv2.warpAffine(rgb, M64, (64, 64), flags=interp64, borderMode=cv2.BORDER_REFLECT_101)

        img128 = None
        if want_128 and iod >= MIN_IOD_128:
            M128 = M64.copy()
            M128 *= 2.0
            interp128 = cv2.INTER_AREA if iod > (CANON_EYE_R[0] - CANON_EYE_L[0]) * 128.0 else cv2.INTER_CUBIC
            img128 = cv2.warpAffine(rgb, M128, (128, 128), flags=interp128, borderMode=cv2.BORDER_REFLECT_101)

        return {"img64": img64, "img128": img128, "iod": float(iod)}, "ok"


class VitPersianPurifier:
    """Batched ViT-B/16 Persian breed scorer on Apple MPS."""

    def __init__(self):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(VIT_MODEL_ID)
        self.model = AutoModelForImageClassification.from_pretrained(VIT_MODEL_ID).to(self.device).eval()
        self.persian_idx = 31
        for k, v in self.model.config.label2id.items():
            if k.lower() == "persian":
                self.persian_idx = int(v)
                break

    @torch.no_grad()
    def score_arrays(self, arrs: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
        if not arrs:
            return np.zeros((0,), dtype=np.float32)
        probs = []
        for i in range(0, len(arrs), batch_size):
            batch = [Image.fromarray(a) for a in arrs[i : i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            logits = self.model(**inputs).logits.float()
            p = torch.softmax(logits, dim=-1)[:, self.persian_idx]
            probs.append(p.cpu().numpy().astype(np.float32))
        return np.concatenate(probs, axis=0)


def compute_phash64(img64: np.ndarray) -> tuple[np.uint64, np.uint64]:
    """64-bit DCT pHash for an RGB image and its horizontal flip."""
    gray = cv2.cvtColor(img64, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)

    def _dct_hash(mat: np.ndarray) -> np.uint64:
        dct = cv2.dct(mat)
        block = dct[:8, :8].flatten()
        # Exclude DC term [0] from median threshold
        med = float(np.median(block[1:]))
        bits = (block > med).astype(np.uint64)
        h = np.uint64(0)
        for idx in range(64):
            if bits[idx]:
                h |= np.uint64(1) << np.uint64(idx)
        return h

    return _dct_hash(small), _dct_hash(small[:, ::-1].copy())


# Precomputed popcount lookup table for fast vectorized uint64 Hamming distance
_POPCNT16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


def hamming_dist_vec(h: np.uint64, arr: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(arr, h)
    return (
        _POPCNT16[x & np.uint64(0xFFFF)]
        + _POPCNT16[(x >> np.uint64(16)) & np.uint64(0xFFFF)]
        + _POPCNT16[(x >> np.uint64(32)) & np.uint64(0xFFFF)]
        + _POPCNT16[(x >> np.uint64(48)) & np.uint64(0xFFFF)]
    )


def deduplicate_records(
    imgs64: np.ndarray,
    iods: np.ndarray,
    priorities: np.ndarray,
    max_dist: int,
    label: str,
) -> np.ndarray:
    """
    Returns sorted indices of unique images (keeping highest-priority, highest-IOD copy).
    Checks both original and horizontally flipped 64-bit DCT pHash.
    """
    n = len(imgs64)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)

    t0 = time.time()
    hashes = np.empty(n, dtype=np.uint64)
    hashes_flip = np.empty(n, dtype=np.uint64)
    for i in range(n):
        h, hf = compute_phash64(imgs64[i])
        hashes[i] = h
        hashes_flip[i] = hf

    # Sort descending by (priority, iod) so best quality copy wins
    order = np.lexsort((-iods, -priorities))

    kept_idx = []
    kept_hashes = np.empty(n, dtype=np.uint64)
    k = 0
    for idx in order:
        h = hashes[idx]
        hf = hashes_flip[idx]
        if k > 0:
            active = kept_hashes[:k]
            if int(hamming_dist_vec(h, active).min()) <= max_dist:
                continue
            if int(hamming_dist_vec(hf, active).min()) <= max_dist:
                continue
        kept_idx.append(int(idx))
        kept_hashes[k] = h
        k += 1

    print(
        f"[dedup:{label}] {n} -> {k} unique (dropped {n - k} dups, max_hamming={max_dist}, {time.time() - t0:.1f}s)",
        flush=True,
    )
    return np.array(kept_idx, dtype=np.int64)


# ---------------------------------------------------------------------------
# Dataset Iterators — yield (pil_image, role) where role in {"labeled_persian", "mine_cat", "other_cat"}
# ---------------------------------------------------------------------------

def iter_oxford() -> Iterator[tuple[Image.Image, str]]:
    ds = load_dataset("timm/oxford-iiit-pet", split="train+test")
    pidx = ds.features["label"].names.index("persian")
    cat_idx = ds.features["label_cat_dog"].names.index("cat")
    for row in ds:
        if row["label"] == pidx:
            yield row["image"], "labeled_persian"
        elif row["label_cat_dog"] == cat_idx:
            yield row["image"], "other_cat"


def iter_rekzi() -> Iterator[tuple[Image.Image, str]]:
    zip_path = hf_hub_download("Rekzi/cat-breeds", "cat_breeds_4.zip", repo_type="dataset")
    with zipfile.ZipFile(zip_path, "r") as z:
        names = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n]
        for name in names:
            folder = name.split("/")[-2].lower() if "/" in name else ""
            role = "labeled_persian" if "persian" in folder else "other_cat"
            try:
                raw = z.read(name)
                im = Image.open(io.BytesIO(raw))
                im.load()
                yield im, role
            except Exception:
                continue


def iter_imagemeow() -> Iterator[tuple[Image.Image, str]]:
    ds = load_dataset("Woleek/imagemeow")
    for sp in ds:
        d = ds[sp]
        names = [n.lower() for n in d.features["label"].names]
        for row in d:
            lbl = names[row["label"]]
            if "persian" in lbl:
                role = "labeled_persian"
            elif lbl in IMAGEMEOW_MINE_LABELS:
                role = "mine_cat"
            else:
                role = "other_cat"
            yield row["image"], role


def iter_navhci() -> Iterator[tuple[Image.Image, str]]:
    ds = load_dataset("navhci/cat-breed-class")
    for sp in ds:
        d = ds[sp]
        names = [n.lower() for n in d.features["label"].names]
        for row in d:
            lbl = names[row["label"]]
            role = "labeled_persian" if "persian" in lbl else "other_cat"
            yield row["image"], role


def iter_afhqv2() -> Iterator[tuple[Image.Image, str]]:
    # Only download shards 07..12 which contain all 5,558 AFHQv2 cats (shards 00..06 are dogs/wild only)
    cat_shards = [f"data/train-{i:05d}-of-00013.parquet" for i in range(7, 13)]
    ds = load_dataset("huggan/AFHQv2", data_files={"train": cat_shards}, split="train")
    label_col = "label" if "label" in ds.column_names else None
    cat_id = 0
    if label_col and hasattr(ds.features[label_col], "names"):
        for idx, name in enumerate(ds.features[label_col].names):
            if "cat" in name.lower():
                cat_id = idx
                break
    for row in ds:
        if label_col is not None and row[label_col] != cat_id:
            continue
        im = row["image"]
        if isinstance(im, dict):
            raw = im.get("bytes")
            if raw is None:
                continue
            try:
                im = Image.open(io.BytesIO(raw))
                im.load()
            except Exception:
                continue
        yield im, "mine_cat"


def iter_catfaces() -> Iterator[tuple[Image.Image, str]]:
    ds = load_dataset("cvdl/catfaces", split="train")
    img_col = "img" if "img" in ds.column_names else "image"
    for row in ds:
        yield row[img_col], "mine_cat"


def process_source(
    source_name: str,
    iterator_fn,
    aligner: CatFaceAligner,
    purifier: VitPersianPurifier,
    is_tight_crop: bool = False,
    want_128: bool = True,
) -> dict:
    """Aligns + ViT-scores one dataset source with disk caching."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{source_name}.npz")
    meta_path = os.path.join(CACHE_DIR, f"{source_name}.json")
    if os.path.exists(cache_path) and os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        print(f"[cache hit] {source_name}: {meta['kept']} aligned faces", flush=True)
        return meta

    t0 = time.time()
    reasons = Counter()
    imgs64: list[np.ndarray] = []
    imgs128: list[np.ndarray] = []
    has128: list[bool] = []
    iods: list[float] = []
    roles: list[int] = []  # 0=other_cat, 1=mine_cat, 2=labeled_persian
    role_map = {"other_cat": 0, "mine_cat": 1, "labeled_persian": 2}

    seen = 0
    for im, role in iterator_fn():
        seen += 1
        res, reason = aligner.align(im, is_tight_crop=is_tight_crop, want_128=want_128)
        reasons[reason] += 1
        if res is not None:
            imgs64.append(res["img64"])
            if res["img128"] is not None:
                imgs128.append(res["img128"])
                has128.append(True)
            else:
                has128.append(False)
            iods.append(res["iod"])
            roles.append(role_map[role])
        if seen % 2000 == 0:
            rate = seen / max(time.time() - t0, 1e-3)
            print(
                f"  [{source_name}] seen={seen} kept={len(imgs64)} ({rate:.1f} img/s) reasons={dict(reasons.most_common(4))}",
                flush=True,
            )

    kept = len(imgs64)
    arr64 = np.stack(imgs64, axis=0) if kept else np.zeros((0, 64, 64, 3), dtype=np.uint8)
    arr128 = np.stack(imgs128, axis=0) if imgs128 else np.zeros((0, 128, 128, 3), dtype=np.uint8)
    arr_has128 = np.array(has128, dtype=np.bool_)
    arr_iod = np.array(iods, dtype=np.float32)
    arr_role = np.array(roles, dtype=np.uint8)

    # Run ViT Persian purifier on all labeled_persian (role==2) and mine_cat (role==1)
    vit_p = np.zeros((kept,), dtype=np.float32)
    score_indices = np.where(arr_role >= 1)[0]
    if len(score_indices) > 0:
        t_vit = time.time()
        # Use sharp 128x128 crop when available, otherwise 64x64
        idx128_map = np.cumsum(arr_has128) - 1
        to_score = [arr128[idx128_map[i]] if arr_has128[i] else arr64[i] for i in score_indices]
        probs = purifier.score_arrays(to_score, batch_size=64)
        vit_p[score_indices] = probs
        print(
            f"  [{source_name}] ViT scored {len(score_indices)} images in {time.time() - t_vit:.1f}s "
            f"(>=0.70: {int((probs >= 0.70).sum())}, >=0.85: {int((probs >= 0.85).sum())})",
            flush=True,
        )

    np.savez(
        cache_path,
        imgs64=arr64,
        imgs128=arr128,
        has128=arr_has128,
        iod=arr_iod,
        role=arr_role,
        vit_p=vit_p,
    )
    meta = {
        "source": source_name,
        "seen": seen,
        "kept": kept,
        "kept_128": int(len(arr128)),
        "labeled_aligned": int((arr_role == 2).sum()),
        "labeled_pass_70": int(((arr_role == 2) & (vit_p >= VIT_LABELED_THRESH)).sum()),
        "mined_candidates": int((arr_role == 1).sum()),
        "mined_pass_85": int(((arr_role == 1) & (vit_p >= VIT_MINED_THRESH)).sum()),
        "reasons": dict(reasons),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[done:{source_name}] {json.dumps(meta)}", flush=True)
    return meta


def save_contact_sheet(arr: np.ndarray, out_path: str, cols: int, rows: int, tile_px: int = 128):
    n = len(arr)
    if n == 0:
        return
    sheet = Image.new("RGB", (cols * tile_px, rows * tile_px))
    total = cols * rows
    if n <= total:
        indices = list(range(n))
    else:
        indices = np.linspace(0, n - 1, total, dtype=int).tolist()
    for slot, idx in enumerate(indices):
        r, c = divmod(slot, cols)
        im = Image.fromarray(arr[idx])
        if im.size != (tile_px, tile_px):
            im = im.resize((tile_px, tile_px), Image.Resampling.NEAREST)
        sheet.paste(im, (c * tile_px, r * tile_px))
    sheet.save(out_path)
    print(f"Saved {out_path} ({cols}x{rows}, {tile_px}px tiles from N={n})", flush=True)


def main():
    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    aligner = CatFaceAligner()
    purifier = VitPersianPurifier()

    # Order: high-res labeled sources first, then AFHQv2, then 64px cvdl/catfaces
    sources = [
        # (name, fn, is_tight_crop, want_128, priority)
        ("oxford", iter_oxford, False, True, 5),
        ("afhqv2", iter_afhqv2, False, True, 5),
        ("navhci", iter_navhci, False, True, 4),
        ("imagemeow", iter_imagemeow, False, True, 3),
        ("rekzi", iter_rekzi, False, True, 3),
        ("catfaces", iter_catfaces, True, False, 1),
    ]

    source_stats = {}
    for name, fn, tight, want128, _prio in sources:
        source_stats[name] = process_source(
            name, fn, aligner, purifier, is_tight_crop=tight, want_128=want128
        )

    # Assemble Persian & General Cat pools
    p_imgs64, p_iods, p_prios, p_is_mined, p_src, p_vit = [], [], [], [], [], []
    p_imgs128, p_iods128, p_prios128, p_vit128 = [], [], [], []

    c_imgs64, c_iods, c_prios = [], [], []
    c_imgs128, c_iods128, c_prios128 = [], [], []

    for name, _fn, _tight, _want128, prio in sources:
        d = np.load(os.path.join(CACHE_DIR, f"{name}.npz"))
        imgs64 = d["imgs64"]
        imgs128 = d["imgs128"]
        has128 = d["has128"]
        iod = d["iod"]
        role = d["role"]
        vit_p = d["vit_p"]
        n = len(imgs64)
        if n == 0:
            continue

        # Build lookup from global index -> imgs128 index
        idx128_map = np.cumsum(has128) - 1

        # General cats: ALL aligned cats (including Persians)
        c_imgs64.append(imgs64)
        c_iods.append(iod)
        c_prios.append(np.full(n, prio, dtype=np.int32))
        if len(imgs128) > 0:
            c_imgs128.append(imgs128)
            c_iods128.append(iod[has128])
            c_prios128.append(np.full(len(imgs128), prio, dtype=np.int32))

        # Pure Persians: labeled >= 0.70 OR mined >= 0.85
        is_labeled_pass = (role == 2) & (vit_p >= VIT_LABELED_THRESH)
        is_mined_pass = (role == 1) & (vit_p >= VIT_MINED_THRESH)
        p_mask = is_labeled_pass | is_mined_pass
        if p_mask.any():
            p_imgs64.append(imgs64[p_mask])
            p_iods.append(iod[p_mask])
            p_prios.append(np.full(int(p_mask.sum()), prio, dtype=np.int32))
            p_is_mined.append(is_mined_pass[p_mask])
            p_src.extend([name] * int(p_mask.sum()))
            p_vit.append(vit_p[p_mask])

            p128_mask = p_mask & has128
            if p128_mask.any():
                p128_indices = idx128_map[p128_mask]
                p_imgs128.append(imgs128[p128_indices])
                p_iods128.append(iod[p128_mask])
                p_prios128.append(np.full(int(p128_mask.sum()), prio, dtype=np.int32))
                p_vit128.append(vit_p[p128_mask])

    # Concatenate & Deduplicate Persians (64x64)
    all_p64 = np.concatenate(p_imgs64, axis=0)
    all_p_iod = np.concatenate(p_iods, axis=0)
    all_p_prio = np.concatenate(p_prios, axis=0)
    all_p_mined = np.concatenate(p_is_mined, axis=0)
    all_p_vit = np.concatenate(p_vit, axis=0)
    all_p_src = np.array(p_src)

    keep_p64 = deduplicate_records(all_p64, all_p_iod, all_p_prio, PHASH_DIST_PERSIAN, "persian_64")
    persian_64 = all_p64[keep_p64]
    persian_64_mined_mask = all_p_mined[keep_p64]
    persian_64_vit = all_p_vit[keep_p64]
    persian_64_src = Counter(all_p_src[keep_p64].tolist())

    # Deduplicate high-res Persians (128x128) using their 64x64 downsamples for identical pHash logic
    all_p128 = np.concatenate(p_imgs128, axis=0)
    all_p128_64 = np.stack(
        [cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA) for a in all_p128], axis=0
    )
    keep_p128 = deduplicate_records(
        all_p128_64,
        np.concatenate(p_iods128, axis=0),
        np.concatenate(p_prios128, axis=0),
        PHASH_DIST_PERSIAN,
        "persian_128",
    )
    persian_128 = all_p128[keep_p128]
    persian_128_vit = np.concatenate(p_vit128, axis=0)[keep_p128]

    # Deduplicate General Cats (64x64 & 128x128)
    all_c64 = np.concatenate(c_imgs64, axis=0)
    keep_c64 = deduplicate_records(
        all_c64,
        np.concatenate(c_iods, axis=0),
        np.concatenate(c_prios, axis=0),
        PHASH_DIST_CATS,
        "cats_64",
    )
    cats_64 = all_c64[keep_c64]

    all_c128 = np.concatenate(c_imgs128, axis=0)
    all_c128_64 = np.stack(
        [cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA) for a in all_c128], axis=0
    )
    keep_c128 = deduplicate_records(
        all_c128_64,
        np.concatenate(c_iods128, axis=0),
        np.concatenate(c_prios128, axis=0),
        PHASH_DIST_CATS,
        "cats_128",
    )
    cats_128 = all_c128[keep_c128]

    # Shuffle deterministically before saving so training batches & visual grids mix all sources evenly
    rng = np.random.default_rng(42)
    persian_64 = persian_64[rng.permutation(len(persian_64))]
    persian_128 = persian_128[rng.permutation(len(persian_128))]
    cats_64 = cats_64[rng.permutation(len(cats_64))]
    cats_128 = cats_128[rng.permutation(len(cats_128))]

    # Save final clean arrays
    np.save(os.path.join(OUT_DIR, "persian_aligned_64.npy"), persian_64)
    np.save(os.path.join(OUT_DIR, "persian_aligned_128.npy"), persian_128)
    np.save(os.path.join(OUT_DIR, "cats_aligned_64.npy"), cats_64)
    np.save(os.path.join(OUT_DIR, "cats_aligned_128.npy"), cats_128)

    # Save visual verification grids
    save_contact_sheet(persian_128, os.path.join(OUT_DIR, "persian_aligned_grid.png"), cols=8, rows=8, tile_px=128)
    mined_64_only = all_p64[keep_p64][persian_64_mined_mask]
    if len(mined_64_only) > 0:
        mined_64_only = mined_64_only[rng.permutation(len(mined_64_only))]
        save_contact_sheet(mined_64_only, os.path.join(OUT_DIR, "persian_mined_grid.png"), cols=8, rows=4, tile_px=96)
    save_contact_sheet(cats_128, os.path.join(OUT_DIR, "cats_aligned_grid.png"), cols=8, rows=4, tile_px=128)

    stats = {
        "canonical_anchors": {
            "eye_left": CANON_EYE_L,
            "eye_right": CANON_EYE_R,
            "nose": CANON_NOSE,
        },
        "thresholds": {
            "max_roll_deg": MAX_ROLL_DEG,
            "max_nose_x": MAX_NOSE_X,
            "min_inbounds_frac": MIN_INBOUNDS_FRAC,
            "min_iod_64": MIN_IOD_64,
            "min_iod_128": MIN_IOD_128,
            "vit_labeled_thresh": VIT_LABELED_THRESH,
            "vit_mined_thresh": VIT_MINED_THRESH,
            "phash_dist_persian": PHASH_DIST_PERSIAN,
            "phash_dist_cats": PHASH_DIST_CATS,
        },
        "outputs": {
            "persian_aligned_64": list(persian_64.shape),
            "persian_aligned_128": list(persian_128.shape),
            "cats_aligned_64": list(cats_64.shape),
            "cats_aligned_128": list(cats_128.shape),
            "persian_64_mean_vit": round(float(persian_64_vit.mean() * 100.0), 2),
            "persian_128_mean_vit": round(float(persian_128_vit.mean() * 100.0), 2),
            "persian_64_by_source": dict(persian_64_src),
            "persian_64_mined_count": int(persian_64_mined_mask.sum()),
        },
        "sources": source_stats,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")

    print("\n=== DATA_V2 SUMMARY ===")
    print(json.dumps(stats["outputs"], indent=2), flush=True)


COAT_CLASS_NAMES = [
    "white/cream",
    "ginger/golden",
    "silver/gray",
    "black/smoke",
    "calico/bicolor/tabby",
]

COAT_SUB_PROMPTS = [
    [
        "a photo of a solid white Persian cat",
        "a photo of a pale cream Persian cat",
        "a photo of a snowy white fluffy cat",
        "a photo of a light beige cream fluffy cat",
    ],
    [
        "a photo of a ginger orange Persian cat",
        "a photo of a golden yellow Persian cat",
        "a photo of a red marmalade fluffy cat",
        "a photo of a warm apricot orange fluffy cat",
    ],
    [
        "a photo of a solid gray Persian cat",
        "a photo of a silver chinchilla Persian cat",
        "a photo of a blue-gray fluffy cat",
        "a photo of a shaded silver gray fluffy cat",
    ],
    [
        "a photo of a solid black Persian cat",
        "a photo of a dark black smoke Persian cat",
        "a photo of a jet black fluffy cat",
        "a photo of a dark charcoal brown fluffy cat",
    ],
    [
        "a photo of a calico tricolor Persian cat",
        "a photo of a tortoiseshell mottled Persian cat",
        "a photo of a black and white tuxedo bicolor cat",
        "a photo of a brown striped tabby Persian cat",
    ],
]


@torch.no_grad()
def tag_persian_coats_cpu():
    """CPU-only zero-shot CLIP ViT-B/32 coat-color tagging into 5 clean coat classes (0..4)."""
    from PIL import ImageDraw
    from transformers import CLIPModel, CLIPProcessor

    device = torch.device("cpu")
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()

    groups = []
    for prompts in COAT_SUB_PROMPTS:
        inp = processor(text=prompts, return_tensors="pt", padding=True)
        out = model.get_text_features(**inp)
        if not isinstance(out, torch.Tensor):
            out = out.pooler_output
        out = out / out.norm(dim=-1, keepdim=True)
        groups.append(out)

    def _tag(arr: np.ndarray, batch_size: int = 64):
        all_img = []
        for i in range(0, len(arr), batch_size):
            imgs = [Image.fromarray(a) for a in arr[i : i + batch_size]]
            inp = processor(images=imgs, return_tensors="pt")
            out = model.get_image_features(**inp)
            if not isinstance(out, torch.Tensor):
                out = out.pooler_output
            out = out / out.norm(dim=-1, keepdim=True)
            all_img.append(out)
        img_embs = torch.cat(all_img, dim=0)
        scores = torch.stack([(img_embs @ g.T).max(dim=1).values for g in groups], dim=1).numpy()
        return scores.argmax(axis=1).astype(np.int64), scores

    p128 = np.load(os.path.join(OUT_DIR, "persian_aligned_128.npy"))
    p64 = np.load(os.path.join(OUT_DIR, "persian_aligned_64.npy"))
    lbl128, sc128 = _tag(p128)
    lbl64, _ = _tag(p64)
    np.save(os.path.join(OUT_DIR, "persian_coat_labels_64.npy"), lbl64)
    np.save(os.path.join(OUT_DIR, "persian_coat_labels_128.npy"), lbl128)

    with open(os.path.join(OUT_DIR, "coat_classes.json"), "w") as f:
        json.dump({str(i): name for i, name in enumerate(COAT_CLASS_NAMES)}, f, indent=2)
        f.write("\n")

    cols, tile, hdr = 10, 128, 24
    sheet = Image.new("RGB", (cols * tile, 5 * (tile + hdr)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for cls in range(5):
        idxs = np.where(lbl128 == cls)[0]
        y0 = cls * (tile + hdr)
        draw.text(
            (8, y0 + 5),
            f"{cls}: {COAT_CLASS_NAMES[cls]}  (N_128={len(idxs)}, N_64={int((lbl64 == cls).sum())})",
            fill=(240, 240, 240),
        )
        s = sc128[idxs]
        top2 = np.partition(s, -2, axis=1)[:, -2:]
        order = idxs[np.argsort(-(top2[:, 1] - top2[:, 0]))]
        picks = order[np.linspace(0, len(order) - 1, min(cols, len(order)), dtype=int)] if len(order) else []
        for c, idx in enumerate(picks):
            sheet.paste(Image.fromarray(p128[idx]), (c * tile, y0 + hdr))
    sheet.save(os.path.join(OUT_DIR, "coat_audit.png"))
    print("Saved coat labels and data_v2/coat_audit.png", flush=True)


if __name__ == "__main__":
    import sys

    if "--tag-coats" in sys.argv:
        tag_persian_coats_cpu()
    else:
        main()
