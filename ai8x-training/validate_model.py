"""
Visual validation of ai85tinierssdface on WiderFace validation images.

Usage (from ai8x-training dir with ai8x-training venv active):
    python validate_model.py [--checkpoint path] [--num-images N] [--min-score T]

Saves annotated images to  validate_output/  showing:
  - Ground truth boxes (green)
  - Predicted boxes at progressively lower score thresholds (red/orange/yellow)
Also prints raw score statistics so you can see if the model is outputting
anything useful at all.
"""

import argparse
import os
import sys
import importlib.util

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# ── bootstrap ai8x-training path ────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
import ai8x

# ── load model class ─────────────────────────────────────────────────────────
spec = importlib.util.spec_from_file_location(
    'ai85net_tinierssd_face',
    os.path.join(os.path.dirname(__file__), 'models', 'ai85net-tinierssd-face.py')
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
TinierSSDFace = mod.TinierSSDFace

# ── constants ────────────────────────────────────────────────────────────────
IMAGE_W, IMAGE_H = 168, 224          # model input size
VAL_IMG_DIR = 'datasets/widerface/val/images'
VAL_LBL_DIR = 'datasets/widerface/val/labels'
OUT_DIR     = 'validate_output'

# score thresholds to visualise (descending — red is highest confidence)
SCORE_THRESHOLDS = [0.75, 0.5, 0.3, 0.1]
THRESHOLD_COLORS = ['red', 'orange', 'yellow', 'cyan']


# ─────────────────────────────────────────────────────────────────────────────
def load_model(checkpoint_path):
    ai8x.set_device(85, simulate=False, round_avg=False)
    model = TinierSSDFace(
        num_classes=2,
        aspect_ratios=TinierSSDFace.default_aspect_ratios,
        bias=True,
        device='cpu',
    )
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    epoch = ckpt.get('epoch', '?')
    print(f"  Epoch: {epoch}  |  Keys: {len(state)}")
    return model


def preprocess_image(img_path):
    """Load image, resize to 168×224, convert to normalised float tensor."""
    img = Image.open(img_path).convert('RGB')
    orig_w, orig_h = img.size
    img_resized = img.resize((IMAGE_W, IMAGE_H), Image.BILINEAR)
    arr = np.array(img_resized, dtype=np.float32) / 255.0   # [0,1]
    # Normalise to [-0.5, 0.5] (same as ai8x-training default)
    arr = arr - 0.5
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # 1×3×H×W
    return tensor, img_resized, orig_w, orig_h


def load_gt_boxes(lbl_path, img_w, img_h):
    """Parse YOLO-format label file → list of (x1,y1,x2,y2) in pixel coords."""
    boxes = []
    if not os.path.exists(lbl_path):
        return boxes
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = (cx - bw / 2) * img_w
            y1 = (cy - bh / 2) * img_h
            x2 = (cx + bw / 2) * img_w
            y2 = (cy + bh / 2) * img_h
            boxes.append((x1, y1, x2, y2))
    return boxes


def decode_predictions(model, locs, scores):
    """
    Decode raw locs+scores using the model's prior boxes.
    Returns list of (score, cx, cy, w, h) in [0,1] image coords.
    """
    priors = model.priors_cxcy  # [N_priors, 4]  cx cy w h
    # locs: [1, N_priors, 4]  (gcxgcy, gwgh offsets)
    # scores: [1, N_priors, n_classes]
    locs   = locs.squeeze(0)    # [N_priors, 4]
    scores = scores.squeeze(0)  # [N_priors, n_classes]

    # Apply softmax to get class probabilities
    probs = F.softmax(scores, dim=1)  # [N, n_classes]
    face_probs = probs[:, 1]           # class 1 = face

    # Decode offsets → cx,cy,w,h  (standard SSD decoding)
    pred_cx = locs[:, 0] * priors[:, 2] / 10 + priors[:, 0]
    pred_cy = locs[:, 1] * priors[:, 3] / 10 + priors[:, 1]
    pred_w  = torch.exp(locs[:, 2] / 5) * priors[:, 2]
    pred_h  = torch.exp(locs[:, 3] / 5) * priors[:, 3]

    results = []
    for i in range(len(face_probs)):
        results.append((
            face_probs[i].item(),
            pred_cx[i].item(),
            pred_cy[i].item(),
            pred_w[i].item(),
            pred_h[i].item(),
        ))
    return results


def draw_boxes(img, gt_boxes, predictions, threshold, img_w, img_h):
    draw = ImageDraw.Draw(img)

    # Draw ground truth in green
    for (x1, y1, x2, y2) in gt_boxes:
        draw.rectangle([x1, y1, x2, y2], outline='lime', width=2)

    # Draw predictions above threshold in red
    kept = 0
    for score, cx, cy, bw, bh in predictions:
        if score < threshold:
            continue
        x1 = (cx - bw / 2) * img_w
        y1 = (cy - bh / 2) * img_h
        x2 = (cx + bw / 2) * img_w
        y2 = (cy + bh / 2) * img_h
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)
        draw.rectangle([x1, y1, x2, y2], outline='red', width=1)
        draw.text((x1, max(0, y1 - 10)), f'{score:.2f}', fill='red')
        kept += 1

    return img, kept


def run(checkpoint, num_images, min_score_display):
    os.makedirs(OUT_DIR, exist_ok=True)
    model = load_model(checkpoint)

    img_files = sorted(os.listdir(VAL_IMG_DIR))[:num_images]
    print(f"\nRunning inference on {len(img_files)} images...")
    print(f"Saving annotated images to  {OUT_DIR}/\n")

    all_top_scores = []

    for idx, fname in enumerate(img_files):
        stem = os.path.splitext(fname)[0]
        img_path = os.path.join(VAL_IMG_DIR, fname)
        lbl_path = os.path.join(VAL_LBL_DIR, stem + '.txt')

        tensor, img_resized, orig_w, orig_h = preprocess_image(img_path)
        gt_boxes = load_gt_boxes(lbl_path, IMAGE_W, IMAGE_H)

        with torch.no_grad():
            locs, scores_raw = model(tensor)

        predictions = decode_predictions(model, locs, scores_raw)

        # Score statistics
        face_scores = [p[0] for p in predictions]
        top5 = sorted(face_scores, reverse=True)[:5]
        all_top_scores.extend(top5)

        print(f"[{idx+1:3d}/{len(img_files)}] {fname}  GT:{len(gt_boxes)} boxes  "
              f"top5 scores: {[f'{s:.3f}' for s in top5]}")

        # Draw annotated image with chosen threshold
        img_draw = img_resized.copy().convert('RGB')
        img_draw, n_kept = draw_boxes(img_draw, gt_boxes, predictions,
                                      min_score_display, IMAGE_W, IMAGE_H)
        out_path = os.path.join(OUT_DIR, f'{stem}_thr{min_score_display:.2f}.png')
        img_draw.save(out_path)

    # Summary statistics
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    arr = np.array(all_top_scores)
    print(f"Top-5 face scores across {len(img_files)} images:")
    print(f"  max:  {arr.max():.4f}")
    print(f"  mean: {arr.mean():.4f}")
    print(f"  p95:  {np.percentile(arr, 95):.4f}")
    print(f"  p50:  {np.percentile(arr, 50):.4f}")
    print()
    if arr.max() < 0.3:
        print("WARNING: Max score is very low (<0.3).")
        print("  → Model is not learning to detect faces at all.")
        print("  → Likely causes: wrong normalisation, too few epochs,")
        print("    or a bug in the training pipeline (check --device flag).")
    elif arr.max() < 0.75:
        print("INFO: Predictions exist but below the 0.75 NMS threshold.")
        print("  → Try re-training with more epochs or lower LR decay.")
        print(f"  → Re-run this script with --min-score 0.1 to see weak boxes.")
    else:
        print("OK: Model produces predictions above 0.75 threshold.")
    print(f"\nAnnotated images saved to: {os.path.abspath(OUT_DIR)}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='logs/2026.05.24-181400/best.pth.tar',
                        help='Path to checkpoint (.pth.tar)')
    parser.add_argument('--num-images', type=int, default=20,
                        help='Number of validation images to process (default 20)')
    parser.add_argument('--min-score', type=float, default=0.1,
                        help='Score threshold for drawing boxes (default 0.1 to see weak preds)')
    args = parser.parse_args()
    run(args.checkpoint, args.num_images, args.min_score)
