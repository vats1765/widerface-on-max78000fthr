"""
Visualize the augmentation pipeline on a few WiderFace images.

Shows one row per source image, columns: original | hflip | CLAHE | sharpen |
color jitter | grayscale | blur | expand | crop | mosaic.

The expand/crop/mosaic tiles are drawn with the resulting bboxes overlaid so
you can sanity-check the geometric augmentations.
"""
import sys, random
from pathlib import Path
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw, ImageFont

TRAIN_DIR = Path("/home/vdixit/vdixit_max78k/ai8x-training")
sys.path.insert(0, str(TRAIN_DIR))

from datasets.widerface import (
    WiderFaceSSD, RandomCLAHE,
    _RANDOM_SHARPNESS, _COLOR_JITTER, _RANDOM_GRAYSCALE, _RANDOM_BLUR,
    ssd_random_expand, ssd_random_crop,
)

# Force-apply (p=1.0) versions so each tile clearly shows its effect.
CLAHE_VIS = RandomCLAHE(p=1.0)
SHARP_VIS = T.RandomAdjustSharpness(sharpness_factor=2.0, p=1.0)
GRAY_VIS = T.Grayscale(num_output_channels=3)
BLUR_VIS = T.GaussianBlur(kernel_size=5, sigma=1.2)

random.seed(7)
val_dir = TRAIN_DIR / "datasets/widerface/val/images"
samples = random.sample(sorted(val_dir.glob("*.jpg")), 3)

THUMB_W, THUMB_H = 168, 224
PAD = 8
LABEL_H = 22

labels = ["original", "h-flip", "CLAHE", "sharpen", "color jitter",
          "grayscale", "blur", "expand", "crop", "mosaic"]
N_TILES = len(labels)

# Build a tiny in-process WiderFaceSSD so the mosaic tile can pull 4 random
# images using the dataset's own _build_mosaic().
ds = WiderFaceSSD(
    root=str(TRAIN_DIR / "datasets/widerface"),
    split="val", augment=False,
)


def _read_yolo_boxes(lbl_path):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, cx, cy, w, h = map(float, parts)
        boxes.append([cx, cy, w, h])
    return boxes


def _draw_boxes(pil_img, boxes_yolo, color=(255, 80, 80)):
    """Overlay normalised (cx,cy,w,h) boxes on a PIL image."""
    if not boxes_yolo:
        return pil_img
    img = pil_img.copy()
    W, H = img.size
    d = ImageDraw.Draw(img)
    for cx, cy, w, h in boxes_yolo:
        x1 = (cx - w / 2) * W
        y1 = (cy - h / 2) * H
        x2 = (cx + w / 2) * W
        y2 = (cy + h / 2) * H
        d.rectangle([x1, y1, x2, y2], outline=color, width=2)
    return img


grid_w = N_TILES * (THUMB_W + PAD) + PAD
grid_h = len(samples) * (THUMB_H + PAD + LABEL_H) + PAD + 36
grid = Image.new("RGB", (grid_w, grid_h), (25, 25, 30))
try:
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
except Exception:
    font = ImageFont.load_default()
draw = ImageDraw.Draw(grid)
draw.text((PAD, 8),
          "WiderFace augmentations preview - each row a different image",
          fill=(220, 220, 255), font=font)

resize = T.Resize((THUMB_H, THUMB_W))

for r, img_path in enumerate(samples):
    img = Image.open(img_path).convert("RGB")
    img = resize(img)
    lbl_path = TRAIN_DIR / "datasets/widerface/val/labels" / (img_path.stem + ".txt")
    boxes = _read_yolo_boxes(lbl_path)

    flipped_boxes = [[1.0 - cx, cy, w, h] for cx, cy, w, h in boxes]
    exp_img, exp_boxes = ssd_random_expand(img, boxes, p=1.0, max_ratio=2.5)
    crop_img, crop_boxes, _ = ssd_random_crop(img, boxes, [1] * len(boxes), p=1.0)
    # _build_mosaic uses the dataset index; pick a random index from the val ds
    mos_idx = random.randint(0, len(ds.images) - 1)
    mos_img, mos_boxes, _ = ds._build_mosaic(mos_idx)

    tiles = [
        _draw_boxes(img, boxes),
        _draw_boxes(TF.hflip(img), flipped_boxes),
        _draw_boxes(CLAHE_VIS(img), boxes),
        _draw_boxes(SHARP_VIS(img), boxes),
        _draw_boxes(_COLOR_JITTER(img), boxes),
        _draw_boxes(GRAY_VIS(img), boxes),
        _draw_boxes(BLUR_VIS(img), boxes),
        _draw_boxes(exp_img.resize((THUMB_W, THUMB_H)), exp_boxes,
                    color=(120, 200, 255)),
        _draw_boxes(crop_img.resize((THUMB_W, THUMB_H)), crop_boxes,
                    color=(120, 255, 160)),
        _draw_boxes(mos_img, mos_boxes, color=(255, 200, 100)),
    ]
    for c, (tile, lbl) in enumerate(zip(tiles, labels)):
        x = PAD + c * (THUMB_W + PAD)
        y = 36 + PAD + r * (THUMB_H + PAD + LABEL_H)
        grid.paste(tile, (x, y))
        ImageDraw.Draw(grid).text((x, y + THUMB_H + 2), lbl,
                                  fill=(200, 200, 200), font=font)

out = Path("/home/vdixit/vdixit_max78k/visualize_augmentations.png")
grid.save(out)
print(f"Saved: {out}")
