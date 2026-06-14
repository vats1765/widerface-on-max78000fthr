#!/usr/bin/env python3
"""
prepare_wider_direct.py
-----------------------
Re-prep WiderFace by resizing each native image DIRECTLY to the model input
size (default 168x224 W x H), instead of the lossy native -> 128x128 -> 224x168
two-step that prepare_wider_txt.py produced.

Why: the 128x128 intermediate threw away ~3x of the high-frequency detail in
small faces before training ever saw them (see prep_fidelity_comparison.png:
sharpness 2.6-4.3x higher on small faces with the direct path). The face PIXEL
size in the model input is unchanged -- this only restores detail/sharpness.

Non-destructive: writes to a SEPARATE output dir (default datasets/widerface_224)
so the existing 128x128 datasets/widerface is left intact for A/B comparison.

Config via env vars (all optional):
  WIDER_NATIVE_ROOT   native WIDER_FACE root (default /mnt/c/Users/Vatsal/WIDER_FACE)
  WIDER_OUT           output dir            (default datasets/widerface_224)
  WIDER_IMG_W         target width          (default 168)
  WIDER_IMG_H         target height         (default 224)
  WIDER_LIMIT         if set, only process this many imgs/split (smoke test)

Identical box math to prepare_wider_txt.py (normalised YOLO cx,cy,w,h), so the
loader, dataset registration, and model input (3,224,168) need NO changes --
just point the Kaggle bundle at this output.
"""
import os
from pathlib import Path

from PIL import Image
from tqdm import tqdm

# ---------------- CONFIG ----------------
ROOT = Path(os.environ.get("WIDER_NATIVE_ROOT", "/mnt/c/Users/Vatsal/WIDER_FACE"))
TRAIN_IMG_DIR = ROOT / "WIDER_train" / "images"
VAL_IMG_DIR = ROOT / "WIDER_val" / "images"
SPLIT_DIR = ROOT / "wider_face_split"

TRAIN_BBX = SPLIT_DIR / "wider_face_train_bbx_gt.txt"
VAL_BBX = SPLIT_DIR / "wider_face_val_bbx_gt.txt"

OUT = Path(os.environ.get("WIDER_OUT", "datasets/widerface_224"))
IMG_SIZE = (int(os.environ.get("WIDER_IMG_W", 168)),
            int(os.environ.get("WIDER_IMG_H", 224)))  # (W, H) -- matches model input
LIMIT = int(os.environ["WIDER_LIMIT"]) if os.environ.get("WIDER_LIMIT") else None
GRAY = os.environ.get("WIDER_GRAY", "0") == "1"   # save 1-ch grayscale (for ai85tinierssdface640)
# ----------------------------------------


def ensure_dirs():
    for split in ["train", "val"]:
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)


def load_bbx_txt(txt_path):
    """Parse WiderFace bbx_gt.txt -> ordered list of (image_name, [boxes]).

    The txt is the canonical, event-grouped order (same as the .mat and the
    existing 128px set), so val_000000 etc. line up across both datasets.
    """
    entries = []
    with open(txt_path, "r") as f:
        lines = f.read().strip().split("\n")
    idx = 0
    while idx < len(lines):
        img_name = lines[idx].strip()
        idx += 1
        num_faces = int(lines[idx].strip())
        idx += 1
        boxes = []
        for _ in range(num_faces):
            parts = list(map(int, lines[idx].split()))
            x, y, w, h = parts[:4]
            boxes.append([x, y, w, h])
            idx += 1
        # WiderFace writes a single padding line "0 0 0 0 ..." when num_faces==0
        if num_faces == 0:
            idx += 1
        entries.append((img_name, boxes))
    return entries


def process_split(split, img_dir, bbx_path):
    print(f"\nProcessing {split} split  ->  direct resize to {IMG_SIZE} (W x H)")
    entries = load_bbx_txt(bbx_path)

    out_img_dir = OUT / split / "images"
    out_lbl_dir = OUT / split / "labels"

    count = 0
    for rel_path, boxes in tqdm(entries):
        if LIMIT is not None and count >= LIMIT:
            break
        img_path = img_dir / rel_path
        if not img_path.exists():
            continue

        img = Image.open(img_path).convert("RGB")
        w0, h0 = img.size

        # THE CHANGE: native -> target in ONE bilinear resize (no 128 middle step)
        img_resized = img.resize(IMG_SIZE, Image.BILINEAR)
        w1, h1 = IMG_SIZE
        sx, sy = w1 / w0, h1 / h0

        yolo_lines = []
        for (x, y, w, h) in boxes:
            if w <= 0 or h <= 0:
                continue
            x1, y1 = x * sx, y * sy
            x2, y2 = (x + w) * sx, (y + h) * sy
            cx = (x1 + x2) / 2 / w1
            cy = (y1 + y2) / 2 / h1
            ww = (x2 - x1) / w1
            hh = (y2 - y1) / h1
            if ww <= 0 or hh <= 0:
                continue
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {ww:.6f} {hh:.6f}")

        if not yolo_lines:
            continue

        if GRAY:
            img_resized = img_resized.convert("L")   # 1-ch grayscale (matches deploy + 3x smaller bundle)

        out_img = f"{split}_{count:06d}.jpg"
        out_lbl = f"{split}_{count:06d}.txt"
        img_resized.save(out_img_dir / out_img, quality=95)
        with open(out_lbl_dir / out_lbl, "w") as f:
            f.write("\n".join(yolo_lines))
        count += 1

    print(f"{split}: {count} images processed.")
    return count


def main():
    assert ROOT.exists(), f"Native WIDER_FACE root not found: {ROOT}"
    ensure_dirs()
    nt = process_split("train", TRAIN_IMG_DIR, TRAIN_BBX)
    nv = process_split("val", VAL_IMG_DIR, VAL_BBX)
    print(f"\nDONE. {nt} train + {nv} val images at {IMG_SIZE} in {OUT}/")
    print("Next: sh kaggle_setup/prepare_upload_224.sh   (bundles this for Kaggle)")


if __name__ == "__main__":
    main()
