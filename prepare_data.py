import os
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from datasets import load_dataset


def crop_square_around_box(img: Image.Image, xmin: float, ymin: float, xmax: float, ymax: float, pad: float = 1.35) -> Image.Image:
    w, h = img.size
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    side = max(xmax - xmin, ymax - ymin) * pad
    side = min(side, float(min(w, h)))
    half = 0.5 * side
    left = max(0.0, min(cx - half, w - side))
    top = max(0.0, min(cy - half, h - side))
    return img.crop((int(round(left)), int(round(top)), int(round(left + side)), int(round(top + side))))


def crop_from_trimap(img: Image.Image, trimap_path: str) -> Image.Image:
    tm = np.array(Image.open(trimap_path))
    # Oxford-IIIT trimap: 1 = foreground, 2 = background, 3 = boundary
    fg = (tm == 1) | (tm == 3)
    ys, xs = np.where(fg)
    if len(xs) < 100:
        w, h = img.size
        m = min(w, h)
        return img.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    bw = xmax - xmin
    bh = ymax - ymin
    # Focus on upper-center head region if foreground is a full-body shot
    head_side = min(bw, bh) * 0.85
    cx = 0.5 * (xmin + xmax)
    cy = ymin + 0.38 * bh
    return crop_square_around_box(img, cx - 0.5 * head_side, cy - 0.5 * head_side, cx + 0.5 * head_side, cy + 0.5 * head_side, pad=1.15)


def main():
    os.makedirs("data", exist_ok=True)
    xml_dir = "data/annotations/xmls"
    trimap_dir = "data/annotations/trimaps"

    ds = load_dataset("timm/oxford-iiit-pet", split="train+test")
    persian_idx = ds.features["label"].names.index("persian")

    imgs_32 = []
    imgs_36 = []
    persian_xml_36 = []
    xml_count = 0
    trimap_count = 0

    for row in ds:
        if row["label"] != persian_idx:
            continue
        img = row["image"].convert("RGB")
        img_id = row["image_id"]
        xml_path = os.path.join(xml_dir, f"{img_id}.xml")
        trimap_path = os.path.join(trimap_dir, f"{img_id}.png")

        is_xml = False
        if os.path.exists(xml_path):
            tree = ET.parse(xml_path)
            bb = tree.find(".//bndbox")
            xmin = float(bb.find("xmin").text)
            ymin = float(bb.find("ymin").text)
            xmax = float(bb.find("xmax").text)
            ymax = float(bb.find("ymax").text)
            sq = crop_square_around_box(img, xmin, ymin, xmax, ymax, pad=1.35)
            xml_count += 1
            is_xml = True
        elif os.path.exists(trimap_path):
            sq = crop_from_trimap(img, trimap_path)
            trimap_count += 1
        else:
            w, h = img.size
            m = min(w, h)
            sq = img.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))

        im32 = sq.resize((32, 32), Image.Resampling.LANCZOS)
        im36 = sq.resize((36, 36), Image.Resampling.LANCZOS)
        arr_im36 = np.array(im36, dtype=np.uint8)
        imgs_32.append(np.array(im32, dtype=np.uint8))
        imgs_36.append(arr_im36)
        if is_xml:
            persian_xml_36.append(arr_im36)

    arr32 = np.stack(imgs_32, axis=0)
    arr36 = np.stack(imgs_36, axis=0)
    arr_pxml36 = np.stack(persian_xml_36, axis=0)
    np.save("data/persian_32.npy", arr32)
    np.save("data/persian_36.npy", arr36)
    np.save("data/persian_xml_36.npy", arr_pxml36)
    print(f"Saved {len(arr32)} aligned Persian cat face crops: {arr32.shape} (xml_head={xml_count}, trimap={trimap_count})")

    # Save an 8x4 contact sheet of 32x32 images (upscaled 3x for viewing)
    grid_w, grid_h = 8, 4
    sheet = Image.new("RGB", (grid_w * 32, grid_h * 32))
    for i in range(min(grid_w * grid_h, len(arr32))):
        r, c = divmod(i, grid_w)
        sheet.paste(Image.fromarray(arr32[i]), (c * 32, r * 32))
    sheet = sheet.resize((grid_w * 96, grid_h * 96), Image.Resampling.NEAREST)
    sheet.save("data/persian_dataset_grid.png")
    print("Saved data/persian_dataset_grid.png")

    # Also build exact XML head-bbox all-cats face dataset from Oxford-IIIT Pet (12 cat breeds, ~1,181 crisp faces)
    all_cats_xml_path = "data/all_cats_xml_36.npy"
    cat_label_id = ds.features["label_cat_dog"].names.index("cat")
    all_cats_xml_36 = []
    for row in ds:
        if row["label_cat_dog"] != cat_label_id:
            continue
        img_id = row["image_id"]
        xml_path = os.path.join(xml_dir, f"{img_id}.xml")
        if not os.path.exists(xml_path):
            continue
        img = row["image"].convert("RGB")
        tree = ET.parse(xml_path)
        bb = tree.find(".//bndbox")
        xmin = float(bb.find("xmin").text)
        ymin = float(bb.find("ymin").text)
        xmax = float(bb.find("xmax").text)
        ymax = float(bb.find("ymax").text)
        sq = crop_square_around_box(img, xmin, ymin, xmax, ymax, pad=1.35)
        im36 = sq.resize((36, 36), Image.Resampling.LANCZOS)
        all_cats_xml_36.append(np.array(im36, dtype=np.uint8))

    arr_cats = np.stack(all_cats_xml_36, axis=0)
    np.save(all_cats_xml_path, arr_cats)
    print(f"Saved {len(arr_cats)} exact XML head-bbox Oxford-IIIT cat faces: {arr_cats.shape}", flush=True)

    sheet2 = Image.new("RGB", (grid_w * 32, grid_h * 32))
    step = max(1, len(arr_cats) // (grid_w * grid_h))
    for i in range(grid_w * grid_h):
        r, c = divmod(i, grid_w)
        im32 = Image.fromarray(arr_cats[i * step]).crop((2, 2, 34, 34))
        sheet2.paste(im32, (c * 32, r * 32))
    sheet2.resize((grid_w * 96, grid_h * 96), Image.Resampling.NEAREST).save("data/all_cats_grid.png")
    print("Saved data/all_cats_grid.png", flush=True)


if __name__ == "__main__":
    main()
