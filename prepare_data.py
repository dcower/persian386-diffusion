import os
import numpy as np
from PIL import Image
from datasets import load_dataset

def center_crop_square(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    m = min(w, h)
    left = (w - m) // 2
    top = (h - m) // 2
    return img.crop((left, top, left + m, top + m))

def main():
    os.makedirs("data", exist_ok=True)
    ds = load_dataset("timm/oxford-iiit-pet", split="train+test")
    persian_idx = ds.features["label"].names.index("persian")

    imgs_32 = []
    imgs_64 = []
    for row in ds:
        if row["label"] == persian_idx:
            sq = center_crop_square(row["image"])
            im32 = sq.resize((32, 32), Image.Resampling.LANCZOS)
            im64 = sq.resize((64, 64), Image.Resampling.LANCZOS)
            imgs_32.append(np.array(im32, dtype=np.uint8))
            imgs_64.append(np.array(im64, dtype=np.uint8))

    arr32 = np.stack(imgs_32, axis=0)
    arr64 = np.stack(imgs_64, axis=0)
    np.save("data/persian_32.npy", arr32)
    np.save("data/persian_64.npy", arr64)
    print(f"Saved {len(arr32)} Persian cat images: {arr32.shape}")

    # Save an 8x4 contact sheet of 32x32 images (upscaled 3x for viewing)
    grid_w, grid_h = 8, 4
    sheet = Image.new("RGB", (grid_w * 32, grid_h * 32))
    for i in range(min(grid_w * grid_h, len(arr32))):
        r, c = divmod(i, grid_w)
        sheet.paste(Image.fromarray(arr32[i]), (c * 32, r * 32))
    sheet = sheet.resize((grid_w * 96, grid_h * 96), Image.Resampling.NEAREST)
    sheet.save("data/persian_dataset_grid.png")
    print("Saved data/persian_dataset_grid.png")

if __name__ == "__main__":
    main()
