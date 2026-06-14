"""
Visualize fine-tuned ai85tinierssdface predictions on WiderFace sample images.
Draws GT boxes (green) and model predictions (red) on original-resolution images.
Saves a grid PNG to visualize_output.png.

Run with ai8x-training venv:
  /home/vdixit/.pyenv/versions/ai8x-training/bin/python visualize_facedet.py
"""
import sys
import os
import random
from math import sqrt
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

TRAIN_DIR = Path("/home/vdixit/vdixit_max78k/ai8x-training")
CKPT      = TRAIN_DIR / "logs/2026.05.27-035854/qat_best.pth.tar"
DATA_DIR  = TRAIN_DIR / "datasets/widerface"
OUT_FILE  = Path("/home/vdixit/vdixit_max78k/visualize_output.png")

sys.path.insert(0, str(TRAIN_DIR))

import ai8x
import distiller.apputils as apputils
from pydoc import locate

# ── 1. Initialise ai8x device (must happen before model creation) ──────────
ai8x.set_device(85, False, True)   # 85 = MAX78000, simulate=False, avg_pool_rounding=True

# ── 2. Build model ────────────────────────────────────────────────────────
os.chdir(str(TRAIN_DIR))   # pydoc.locate walks 'models/' relative to cwd
ai85tinierssdface = locate('models.ai85net-tinierssd-face.ai85tinierssdface')

model = ai85tinierssdface(
    num_classes=2,
    num_channels=3,
    dimensions=(168, 224),
    bias=True,
    device='cpu',
)

# ── 3. Fuse BN + apply QAT ────────────────────────────────────────────────
ai8x.fuse_bn_layers(model)
qat_policy = {"start_epoch": 0, "weight_bits": 8, "shift_quantile": 0.995}
ai8x.initiate_qat(model, qat_policy)

# ── 4. Load fine-tuned weights ────────────────────────────────────────────
model = apputils.load_lean_checkpoint(model, str(CKPT), model_device='cpu')
model.eval()
print(f"Loaded checkpoint: {CKPT}")

# ── 5. Pick diverse sample images ────────────────────────────────────────
# Buckets: 1-face easy, 2-3 faces, 4+ faces (crowd)
val_img_dir = DATA_DIR / "val/images"
val_lbl_dir = DATA_DIR / "val/labels"

def parse_labels(lbl_path):
    """Return list of (cx, cy, w, h) normalized from YOLO label file."""
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, cx, cy, w, h = map(float, parts)
        boxes.append((cx, cy, w, h))
    return boxes

all_imgs = sorted(val_img_dir.glob("*.jpg"))
random.seed(42)

# Bucket by face height: "large face" images most likely to get detections
# since model priors cover 35-70% of image size
large_single, large_multi, small_multi, crowd = [], [], [], []
for p in all_imgs:
    boxes = parse_labels(val_lbl_dir / (p.stem + ".txt"))
    if not boxes:
        continue
    max_h = max(b[3] for b in boxes)  # largest face height (normalized)
    n = len(boxes)
    if max_h >= 0.3 and n == 1:
        large_single.append(p)
    elif max_h >= 0.2 and 2 <= n <= 4:
        large_multi.append(p)
    elif 2 <= n <= 6:
        small_multi.append(p)
    elif n >= 7:
        crowd.append(p)

samples = (
    random.sample(large_single, min(3, len(large_single)))
  + random.sample(large_multi,  min(2, len(large_multi)))
  + random.sample(crowd,        min(1, len(crowd)))
)
print(f"Sample images: {[p.name for p in samples]}")

# ── 6. Inference helpers ──────────────────────────────────────────────────
preprocess = T.Compose([T.Resize((224, 168)), T.ToTensor()])

MODEL_W, MODEL_H = 168, 224   # model input width × height

def load_gt_boxes(lbl_path, orig_w, orig_h):
    """Return list of (x1,y1,x2,y2) in original image pixels."""
    boxes = []
    for cx, cy, w, h in parse_labels(lbl_path):
        x1 = (cx - w / 2) * orig_w
        y1 = (cy - h / 2) * orig_h
        x2 = (cx + w / 2) * orig_w
        y2 = (cy + h / 2) * orig_h
        boxes.append((x1, y1, x2, y2))
    return boxes

def run_inference(img_tensor):
    """
    img_tensor: (1, 3, 224, 168) float [0,1]
    Returns list of (x1,y1,x2,y2,score) normalized [0,1].
    """
    with torch.no_grad():
        locs, scores = model(img_tensor)   # (1,1246,4), (1,1246,3)

    det_boxes, det_labels, det_scores = model.detect_objects(
        locs, scores,
        min_score=0.2,   # low threshold — show even uncertain detections
        max_overlap=0.3,
        top_k=20,
    )
    results = []
    for boxes, labels, sc in zip(det_boxes, det_labels, det_scores):
        for b, l, s in zip(boxes, labels, sc):
            if l == 1:   # face class
                x1, y1, x2, y2 = b.tolist()
                results.append((x1, y1, x2, y2, s.item()))
    return results

# ── 7. Render ─────────────────────────────────────────────────────────────
THUMB_W, THUMB_H = 480, 360   # display size per image
COLS = 2
ROWS = (len(samples) + COLS - 1) // COLS
GRID_W = COLS * THUMB_W
GRID_H = ROWS * THUMB_H

grid = Image.new("RGB", (GRID_W, GRID_H), (30, 30, 30))

try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
except Exception:
    font = ImageFont.load_default()
    font_sm = font

for idx, img_path in enumerate(samples):
    orig = Image.open(img_path).convert("RGB")
    orig_w, orig_h = orig.size

    # Prepare model input
    inp = preprocess(orig).unsqueeze(0)    # (1,3,224,168)

    # GT boxes in original pixels
    lbl_path = DATA_DIR / f"val/labels/{img_path.stem}.txt"
    gt_boxes = load_gt_boxes(lbl_path, orig_w, orig_h)

    # Model predictions (normalized [0,1]) → original pixels
    preds = run_inference(inp)

    # Draw on a copy of original
    vis = orig.copy()
    draw = ImageDraw.Draw(vis)

    # GT: green boxes
    for (x1, y1, x2, y2) in gt_boxes:
        draw.rectangle([x1, y1, x2, y2], outline=(0, 230, 0), width=3)

    # Predictions: red boxes + confidence
    for (x1, y1, x2, y2, sc) in preds:
        px1 = x1 * orig_w
        py1 = y1 * orig_h
        px2 = x2 * orig_w
        py2 = y2 * orig_h
        draw.rectangle([px1, py1, px2, py2], outline=(255, 50, 50), width=3)
        label = f"{sc:.2f}"
        # Score label with dark background for legibility
        tw = len(label) * 9
        draw.rectangle([px1, py1, px1 + tw, py1 + 18], fill=(180, 0, 0))
        draw.text((px1 + 2, py1 + 1), label, fill=(255, 255, 80), font=font_sm)

    # Legend block
    n_gt   = len(gt_boxes)
    n_pred = len(preds)
    draw.rectangle([4, 4, 200, 58], fill=(0, 0, 0))
    draw.rectangle([6, 6, 198, 56], outline=(80, 80, 80), width=1)
    draw.text((10, 8),  f"GT:    {n_gt} face(s)",   fill=(0, 230, 0),   font=font)
    draw.text((10, 30), f"Pred: {n_pred} face(s)",  fill=(255, 80, 80), font=font)

    # Filename watermark
    draw.rectangle([4, orig_h - 22, orig_w - 4, orig_h - 2], fill=(0, 0, 0))
    draw.text((6, orig_h - 20), img_path.stem, fill=(200, 200, 200), font=font_sm)

    # Resize to thumbnail and paste into grid
    thumb = vis.resize((THUMB_W, THUMB_H), Image.LANCZOS)
    col = idx % COLS
    row = idx // COLS
    grid.paste(thumb, (col * THUMB_W, row * THUMB_H))

    print(f"  {img_path.name}: GT={n_gt}  Pred={n_pred}  "
          f"scores={[f'{s:.2f}' for _,_,_,_,s in preds]}")

# Title bar
title_bar = Image.new("RGB", (GRID_W, 36), (20, 20, 60))
td = ImageDraw.Draw(title_bar)
try:
    title_font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
except Exception:
    title_font = font
td.text((8, 9), "ai85tinierssdface — Fine-tuned on WiderFace  |  Green = GT  |  Red = Prediction  |  score threshold = 0.20",
        fill=(220, 220, 255), font=title_font)

final = Image.new("RGB", (GRID_W, GRID_H + 36), (30, 30, 30))
final.paste(title_bar, (0, 0))
final.paste(grid, (0, 36))
final.save(OUT_FILE)
print(f"\nSaved: {OUT_FILE}")
