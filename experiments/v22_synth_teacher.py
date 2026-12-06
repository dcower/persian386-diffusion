# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "accelerate",
#   "ai-edge-litert",
#   "datasets",
#   "diffusers>=0.30.0",
#   "huggingface-hub",
#   "numpy",
#   "opencv-python-headless",
#   "pillow",
#   "safetensors",
#   "torch",
#   "torchvision",
#   "transformers",
# ]
# ///
"""
v22 Teacher-Synthesized Studio Persian Portrait Pipeline (`SG161222/RealVisXL_V4.0_Lightning`).

Generates 2,000+ diverse, photorealistic frontal studio Persian cat portraits across a
dynamically balanced 5-coat x 5-eye x 4-lighting matrix using 4-step Euler-trailing
SDXL-Lightning (`cfg=1.0`, `640x640`, ~2.3 s/img on M5 Pro MPS), then filters EVERY
image through the EXACT same pipeline as real `data_v2/`:
  1. CatFLW 48-landmark canonical eye-nose alignment (`prepare_data_v2.CatFaceAligner`):
     locks image-left eye -> (0.35S, 0.47S), image-right eye -> (0.65S, 0.47S), nose -> (0.50S, 0.62S)
  2. ViT-B/16 Persian breed purifier (`dima806/cat_breed_image_detection`), strict P(Persian) >= 0.85
  3. 64-bit DCT pHash deduplication (including horizontal mirrors)

Resumable checkpointing every `--ckpt-every` (default 100) images in `data_v2/_synth_ckpt/`.

Outputs:
  - data_v2/synth_persian_aligned_64.npy   (N, 64, 64, 3) uint8
  - data_v2/synth_persian_aligned_128.npy  (N, 128, 128, 3) uint8
  - data_v2/synth_coat_labels_64.npy       (N,) int64 in {0..4}
  - data_v2/synth_coat_labels_128.npy      (N,) int64 in {0..4}
  - data_v2/synth_persian_grid.png         (8x8 visual verification contact sheet)
  - data_v2/synth_coat_audit.png           (5-coat visual audit grid)
  - data_v2/synth_stats.json               (yield, ViT purity, and per-coat counts)

Usage:
  uv run experiments/v22_synth_teacher.py --download-only          # pre-cache weights (CPU only)
  uv run experiments/v22_synth_teacher.py --target 2000            # run full synthesis on MPS
  uv run experiments/v22_synth_teacher.py --rebuild-only           # re-export arrays from ckpt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from huggingface_hub import snapshot_download

# Import exact canonical aligner, ViT purifier, and pHash deduper from prepare_data_v2.py
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prepare_data_v2 import (
    CatFaceAligner,
    PHASH_DIST_PERSIAN,
    VIT_MODEL_ID,
    VitPersianPurifier,
    deduplicate_records,
    save_contact_sheet,
)

TEACHER_MODEL_ID = "SG161222/RealVisXL_V4.0_Lightning"
OUT_DIR = REPO_ROOT / "data_v2"
CKPT_DIR = OUT_DIR / "_synth_ckpt"

SYNTH_VIT_THRESH = 0.85

# Exact 5 coat classes matching data_v2/persian_coat_labels_{64,128}.npy
COAT_CLASSES: dict[int, tuple[str, list[str]]] = {
    0: (
        "white/cream",
        [
            "pure snowy white",
            "pale ivory cream",
            "bright white show-quality",
            "soft vanilla cream",
            "snow-white longhaired",
        ],
    ),
    1: (
        "ginger/golden",
        [
            "rich ginger orange",
            "golden shaded",
            "warm apricot orange",
            "bright red-orange",
            "honey golden",
        ],
    ),
    2: (
        "silver/gray",
        [
            "silver chinchilla",
            "solid blue-gray",
            "shaded silver",
            "soft pewter gray",
            "light silver-gray",
        ],
    ),
    3: (
        "black/smoke",
        [
            "jet black",
            "black smoke",
            "deep charcoal black",
            "dark chocolate brown",
            "midnight black",
        ],
    ),
    4: (
        "calico/bicolor/tabby",
        [
            "calico tricolor",
            "black and white tuxedo bicolor",
            "tortoiseshell mottled",
            "orange and white bicolor",
            "brown classic tabby",
        ],
    ),
}

EYE_STYLES = [
    "big round copper-orange eyes",
    "big round emerald green eyes",
    "big round sapphire blue eyes",
    "big round golden amber eyes",
    "big round warm hazel eyes",
]

LIGHTING_STYLES = [
    "soft natural window light, creamy bokeh",
    "clean studio portrait lighting, neutral backdrop",
    "warm golden-hour light, soft indoor bokeh",
    "crisp editorial pet photography lighting",
]


def build_prompt_for_coat(coat_id: int, variant_idx: int) -> str:
    """Concise (<55 token) peke-face Persian portrait prompt with zero CLIP truncation."""
    coat_variants = COAT_CLASSES[coat_id][1]
    coat_desc = coat_variants[variant_idx % len(coat_variants)]
    eye_desc = EYE_STYLES[(variant_idx // len(coat_variants)) % len(EYE_STYLES)]
    light_desc = LIGHTING_STYLES[(variant_idx // (len(coat_variants) * len(EYE_STYLES))) % len(LIGHTING_STYLES)]
    return (
        f"head-and-shoulders frontal photo of a {coat_desc} peke-face Persian cat, "
        f"very flat pushed-in nose, huge fluffy cheeks, small round ears, "
        f"{eye_desc} with catchlights, facing camera, {light_desc}, 85mm photo, sharp focus"
    )


def download_teacher_weights() -> str:
    """Downloads fp16 RealVisXL_V4.0_Lightning weights cleanly to HF cache (CPU/network only)."""
    print(f"[download] Caching {TEACHER_MODEL_ID} (fp16 variant) to HF hub cache...", flush=True)
    t0 = time.time()
    local_dir = snapshot_download(
        repo_id=TEACHER_MODEL_ID,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "tokenizer_2/*",
            "text_encoder/config.json",
            "text_encoder/model.fp16.safetensors",
            "text_encoder_2/config.json",
            "text_encoder_2/model.fp16.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ],
    )
    print(f"[download] Cached at {local_dir} in {time.time() - t0:.1f}s", flush=True)
    return local_dir


def load_sdxl_pipeline(device: torch.device):
    from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline

    # bfloat16 on Apple MPS (PyTorch 2.15+) avoids fp16 SDXL VAE NaN overflow cleanly
    dtype = torch.bfloat16 if device.type == "mps" else torch.float32
    pipe = StableDiffusionXLPipeline.from_pretrained(
        TEACHER_MODEL_ID,
        torch_dtype=dtype,
        variant="fp16",
        use_safetensors=True,
    )
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config,
        timestep_spacing="trailing",
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_checkpoints() -> dict:
    """Loads all saved checkpoint shards from CKPT_DIR so runs resume seamlessly."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    state_path = CKPT_DIR / "state.json"
    state = {
        "next_idx": 0,
        "total_generated": 0,
        "align_rejects": {},
        "vit_rejects": 0,
        "coat_gen_counts": [0, 0, 0, 0, 0],
    }
    if state_path.exists():
        with open(state_path, "r") as f:
            state = json.load(f)
        if "coat_gen_counts" not in state:
            state["coat_gen_counts"] = [0, 0, 0, 0, 0]

    shards = sorted(CKPT_DIR.glob("shard_*.npz"))
    imgs64, imgs128, coats, iods, vit_ps = [], [], [], [], []
    for sp in shards:
        d = np.load(sp)
        if len(d["imgs64"]) == 0:
            continue
        imgs64.append(d["imgs64"])
        imgs128.append(d["imgs128"])
        coats.append(d["coats"])
        iods.append(d["iods"])
        vit_ps.append(d["vit_p"])

    data = {
        "imgs64": np.concatenate(imgs64, axis=0) if imgs64 else np.zeros((0, 64, 64, 3), dtype=np.uint8),
        "imgs128": np.concatenate(imgs128, axis=0) if imgs128 else np.zeros((0, 128, 128, 3), dtype=np.uint8),
        "coats": np.concatenate(coats, axis=0) if coats else np.zeros((0,), dtype=np.int64),
        "iods": np.concatenate(iods, axis=0) if iods else np.zeros((0,), dtype=np.float32),
        "vit_p": np.concatenate(vit_ps, axis=0) if vit_ps else np.zeros((0,), dtype=np.float32),
        "num_shards": len(shards),
    }
    return {"state": state, "data": data}


def save_shard(
    shard_id: int,
    buf64: list[np.ndarray],
    buf128: list[np.ndarray],
    buf_coat: list[int],
    buf_iod: list[float],
    buf_vit: list[float],
    state: dict,
):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    shard_path = CKPT_DIR / f"shard_{shard_id:04d}.npz"
    np.savez(
        shard_path,
        imgs64=np.stack(buf64, axis=0) if buf64 else np.zeros((0, 64, 64, 3), dtype=np.uint8),
        imgs128=np.stack(buf128, axis=0) if buf128 else np.zeros((0, 128, 128, 3), dtype=np.uint8),
        coats=np.array(buf_coat, dtype=np.int64),
        iods=np.array(buf_iod, dtype=np.float32),
        vit_p=np.array(buf_vit, dtype=np.float32),
    )
    with open(CKPT_DIR / "state.json", "w") as f:
        json.dump(state, f, indent=2)


def export_final_dataset(data: dict, state: dict, elapsed_sec: float, max_hamming: int = 3):
    """Runs 64-bit DCT pHash dedup and writes final synth_persian_aligned_{64,128}.npy + labels + audit grids."""
    imgs64 = data["imgs64"]
    imgs128 = data["imgs128"]
    coats = data["coats"]
    iods = data["iods"]
    vit_p = data["vit_p"]

    if len(imgs64) == 0:
        print("[export] No accepted synthetic images yet; nothing to export.", flush=True)
        return

    prios = np.ones(len(imgs64), dtype=np.int32)
    keep = deduplicate_records(imgs64, iods, prios, max_hamming, "synth_persian")

    rng = np.random.default_rng(22)
    perm = keep[rng.permutation(len(keep))]

    s64 = imgs64[perm]
    s128 = imgs128[perm]
    scoat = coats[perm]
    svit = vit_p[perm]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "synth_persian_aligned_64.npy", s64)
    np.save(OUT_DIR / "synth_persian_aligned_128.npy", s128)
    np.save(OUT_DIR / "synth_coat_labels_64.npy", scoat)
    np.save(OUT_DIR / "synth_coat_labels_128.npy", scoat)

    # 8x8 overall verification grid
    save_contact_sheet(s128, str(OUT_DIR / "synth_persian_grid.png"), cols=8, rows=8, tile_px=128)

    # 5-row x 8-col per-coat visual audit grid
    cols, tile, hdr = 8, 128, 24
    sheet = Image.new("RGB", (cols * tile, 5 * (tile + hdr)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for c_id in range(5):
        idxs = np.where(scoat == c_id)[0]
        y0 = c_id * (tile + hdr)
        draw.text((8, y0 + 5), f"{c_id}: {COAT_CLASSES[c_id][0]} (N={len(idxs)})", fill=(240, 240, 240))
        picks = idxs[:cols]
        for col, idx in enumerate(picks):
            sheet.paste(Image.fromarray(s128[idx]), (col * tile, y0 + hdr))
    sheet.save(OUT_DIR / "synth_coat_audit.png")

    per_coat = {f"{i}:{COAT_CLASSES[i][0]}": int((scoat == i).sum()) for i in range(5)}
    stats = {
        "teacher_model": TEACHER_MODEL_ID,
        "vit_model": VIT_MODEL_ID,
        "vit_thresh": SYNTH_VIT_THRESH,
        "total_generated": state["total_generated"],
        "accepted_pre_dedup": int(len(imgs64)),
        "accepted_final": int(len(s64)),
        "mean_vit_persian_pct": round(float(svit.mean() * 100.0), 2),
        "per_coat_counts": per_coat,
        "align_rejects": state.get("align_rejects", {}),
        "vit_rejects": state.get("vit_rejects", 0),
        "elapsed_sec": round(elapsed_sec, 1),
    }
    with open(OUT_DIR / "synth_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")

    print("\n=== V22 SYNTH PERSIAN SUMMARY ===")
    print(json.dumps(stats, indent=2), flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="v22 RealVisXL-Lightning Studio Persian Teacher Pipeline")
    p.add_argument("--download-only", action="store_true", help="Pre-cache weights on CPU and exit (no GPU)")
    p.add_argument("--rebuild-only", action="store_true", help="Re-dedup & export from existing checkpoint")
    p.add_argument("--target", type=int, default=2000, help="Target accepted aligned Persians before dedup")
    p.add_argument("--max-gen", type=int, default=3200, help="Hard cap on total SDXL generations")
    p.add_argument("--batch-size", type=int, default=5, help="SDXL batch size")
    p.add_argument("--steps", type=int, default=4, help="RealVisXL Lightning Euler-trailing steps")
    p.add_argument("--cfg", type=float, default=1.0, help="Guidance scale (1.0 = single-pass Lightning)")
    p.add_argument("--size", type=int, default=640, help="Generation resolution (640 recommended on MPS)")
    p.add_argument("--ckpt-every", type=int, default=100, help="Checkpoint shard every N generated images")
    p.add_argument("--seed", type=int, default=22000, help="Base PRNG seed")
    p.add_argument("--max-hamming", type=int, default=3, help="pHash Hamming threshold for canonical studio dedup")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    if args.download_only:
        download_teacher_weights()
        print("[download-only] Verified weights & imports cleanly. Ready for MPS run!", flush=True)
        return

    loaded = load_checkpoints()
    state = loaded["state"]
    data = loaded["data"]

    if args.rebuild_only:
        export_final_dataset(data, state, time.time() - t0, max_hamming=args.max_hamming)
        return

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    coat_accepted = [int((data["coats"] == c).sum()) for c in range(5)]
    print(
        f"[v22-synth] Starting on {device} | target={args.target} max_gen={args.max_gen} "
        f"size={args.size} steps={args.steps} cfg={args.cfg} bs={args.batch_size} | "
        f"resumed={len(data['imgs64'])} accepted ({coat_accepted}) from {state['total_generated']} generated",
        flush=True,
    )

    download_teacher_weights()
    pipe = load_sdxl_pipeline(device)
    aligner = CatFaceAligner()
    purifier = VitPersianPurifier()

    accepted_total = len(data["imgs64"])
    shard_id = data["num_shards"]
    align_rejects = Counter(state.get("align_rejects", {}))
    coat_gen_counts = list(state.get("coat_gen_counts", [0, 0, 0, 0, 0]))

    buf64: list[np.ndarray] = []
    buf128: list[np.ndarray] = []
    buf_coat: list[int] = []
    buf_iod: list[float] = []
    buf_vit: list[float] = []
    gen_since_ckpt = 0

    while accepted_total < args.target and state["total_generated"] < args.max_gen:
        bs = min(args.batch_size, args.max_gen - state["total_generated"])
        coats_b, prompts_b, gens = [], [], []
        # Dynamically schedule underrepresented coats to keep all 5 coat classes balanced
        # Pick the 2-3 lowest-accepted coats proportionally so slower-yield coats (e.g. calico) catch up
        pending = [0, 0, 0, 0, 0]
        for k in range(bs):
            c_id = min(range(5), key=lambda c: (coat_accepted[c] + 0.5 * pending[c], coat_gen_counts[c]))
            pending[c_id] += 1
            v_idx = coat_gen_counts[c_id]
            coat_gen_counts[c_id] += 1
            seed_i = args.seed + state["next_idx"]
            state["next_idx"] += 1
            coats_b.append(c_id)
            prompts_b.append(build_prompt_for_coat(c_id, v_idx))
            gens.append(torch.Generator(device="cpu").manual_seed(seed_i))

        with torch.no_grad():
            out = pipe(
                prompt=prompts_b,
                num_inference_steps=args.steps,
                guidance_scale=args.cfg,
                height=args.size,
                width=args.size,
                generator=gens,
            )

        state["total_generated"] += bs
        gen_since_ckpt += bs

        # Stage 1: Canonical CatFLW 48-landmark alignment
        cand64, cand128, cand_coat, cand_iod = [], [], [], []
        for img, coat_id in zip(out.images, coats_b):
            res, reason = aligner.align(img, is_tight_crop=False, want_128=True)
            if res is None or res["img128"] is None:
                align_rejects[reason if res is None else "low_iod_128"] += 1
                continue
            cand64.append(res["img64"])
            cand128.append(res["img128"])
            cand_coat.append(int(coat_id))
            cand_iod.append(float(res["iod"]))

        # Stage 2: Strict ViT P(Persian) >= 0.85 gate
        if cand128:
            probs = purifier.score_arrays(cand128, batch_size=len(cand128))
            for i, p in enumerate(probs):
                if float(p) >= SYNTH_VIT_THRESH:
                    buf64.append(cand64[i])
                    buf128.append(cand128[i])
                    buf_coat.append(cand_coat[i])
                    buf_iod.append(cand_iod[i])
                    buf_vit.append(float(p))
                    coat_accepted[cand_coat[i]] += 1
                    accepted_total += 1
                else:
                    state["vit_rejects"] = state.get("vit_rejects", 0) + 1

        if gen_since_ckpt >= args.ckpt_every or accepted_total >= args.target or state["total_generated"] >= args.max_gen:
            state["align_rejects"] = dict(align_rejects)
            state["coat_gen_counts"] = coat_gen_counts
            save_shard(shard_id, buf64, buf128, buf_coat, buf_iod, buf_vit, state)
            shard_id += 1
            buf64.clear()
            buf128.clear()
            buf_coat.clear()
            buf_iod.clear()
            buf_vit.clear()
            gen_since_ckpt = 0

            dt = time.time() - t0
            rate = state["total_generated"] / max(dt, 1e-3)
            yield_pct = 100.0 * accepted_total / max(state["total_generated"], 1)
            print(
                f"[ckpt:{shard_id:04d}] gen={state['total_generated']} accepted={accepted_total}/{args.target} "
                f"({yield_pct:.1f}% yield, {rate:.2f} img/s, {dt/60:.1f} min) coats={coat_accepted} "
                f"vit_rej={state.get('vit_rejects', 0)} align_rej={dict(align_rejects.most_common(3))}",
                flush=True,
            )

    # Reload all shards and write final deduplicated arrays + grids
    final_loaded = load_checkpoints()
    export_final_dataset(final_loaded["data"], final_loaded["state"], time.time() - t0, max_hamming=args.max_hamming)


if __name__ == "__main__":
    main()
