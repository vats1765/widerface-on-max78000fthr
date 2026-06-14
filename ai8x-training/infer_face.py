"""
infer_face.py
-------------
Run face detection on a single image using a fine-tuned ai85tinierssdface checkpoint.
Draws bounding boxes and confidence scores, saves the annotated image.

Usage (run from ai8x-training/):
  python infer_face.py --image <path_to_image> [options]

Options:
  --image        Path to input image (required)
  --checkpoint   Path to .pth.tar checkpoint  (default: best fine-tuned checkpoint)
  --out          Output image path            (default: <image_stem>_detected.jpg)
  --min-score    Min confidence to keep a box (default: 0.05)
  --max-overlap  NMS IoU threshold            (default: 0.50)
  --top-k        Max detections before NMS    (default: 500)
  --device       MAX78000 | cpu               (default: MAX78000)
  --no-qat       Skip BN-fusion/QAT init (for plain float checkpoints)
  --show-gt      Overlay ground-truth boxes in blue (looks for <image_stem>.txt labels)
"""

import argparse
import importlib.util
import os
import sys

import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Paths — script must be run from ai8x-training/
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ai8x                    # noqa: E402
import devices as dev_mod      # noqa: E402
import parse_qat_yaml          # noqa: E402

_MODEL_FILE = os.path.join(SCRIPT_DIR, "models", "ai85net-tinierssd-face.py")
_spec = importlib.util.spec_from_file_location("_facedet_model", _MODEL_FILE)
_facedet = importlib.util.module_from_spec(_spec)
sys.modules["_facedet_model"] = _facedet
_spec.loader.exec_module(_facedet)
ai85tinierssdface = _facedet.ai85tinierssdface

QAT_POLICY_FILE = os.path.join(SCRIPT_DIR, "policies", "qat_policy_facedet.yaml")

# Model input dimensions (H × W)
INPUT_H, INPUT_W = 224, 168


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(torch_device):
    # device kwarg must be a torch device string ("cpu"), not the hw target name
    return ai85tinierssdface(
        num_classes=2,
        num_channels=3,
        dimensions=(INPUT_W, INPUT_H),   # (W, H) convention in ai8x
        bias=True,
        weight_bits=None,
        bias_bits=None,
        quantize_activation=False,
        device=str(torch_device),
    )


def load_model(ckpt_path: str, use_qat: bool, torch_device, device_str: str = "MAX78000"):
    # Configure ai8x for the target device (mirrors eval_widerface_difficulty.py)
    if device_str != "cpu":
        dev_num = dev_mod.device(device_str)
        ai8x.set_device(dev_num, simulate=False, round_avg=False, verbose=True)

    model = build_model(torch_device).to(torch_device)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", 0)

    qat_policy = parse_qat_yaml.parse(QAT_POLICY_FILE) if use_qat else {}

    if use_qat and epoch >= qat_policy.get("start_epoch", 1):
        ai8x.fuse_bn_layers(model)

    sd = {k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd, strict=False)

    if use_qat and epoch >= qat_policy.get("start_epoch", 1):
        ai8x.initiate_qat(model, qat_policy)

    ai8x.update_model(model)
    model.eval()

    extras = ckpt.get("extras", {})
    saved_map = extras.get("best_mAP", extras.get("current_mAP", None))
    map_str = f", saved_mAP={float(saved_map):.4f}" if saved_map is not None else ""
    print(f"  Loaded checkpoint: epoch={epoch}{map_str}")
    return model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

_TRANSFORM = T.Compose([T.Resize((INPUT_H, INPUT_W)), T.ToTensor()])


def infer(model, image_path: str, min_score: float, max_overlap: float,
          top_k: int, torch_device) -> tuple:
    """
    Returns:
        orig_img   – original PIL image (unmodified)
        boxes_px   – list of [x1, y1, x2, y2] in original image pixel coords
        scores_out – list of float confidence values
    """
    orig_img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = orig_img.size

    tensor = _TRANSFORM(orig_img).unsqueeze(0).to(torch_device)  # (1,3,H,W)

    with torch.no_grad():
        locs, scores = model(tensor)

    det_boxes, det_labels, det_scores = model.detect_objects(
        locs, scores,
        min_score=min_score,
        max_overlap=max_overlap,
        top_k=top_k,
    )

    # Filter out background placeholder (label=0, score=0 returned when nothing found)
    boxes_norm  = det_boxes[0].cpu()
    labels_out  = det_labels[0].cpu()
    scores_raw  = det_scores[0].cpu()

    face_mask  = (labels_out > 0) & (scores_raw > min_score)
    boxes_norm = boxes_norm[face_mask]
    scores_raw = scores_raw[face_mask]

    scale    = torch.tensor([orig_w, orig_h, orig_w, orig_h], dtype=torch.float32)
    boxes_px = (boxes_norm * scale).clamp(min=0).tolist()

    return orig_img, boxes_px, scores_raw.tolist()


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def load_gt_boxes(image_path: str, img_w: int, img_h: int) -> list:
    """Load YOLO-format GT label file and return pixel boxes [[x1,y1,x2,y2], ...]."""
    stem = os.path.splitext(os.path.basename(image_path))[0]
    label_dir = os.path.join(os.path.dirname(os.path.dirname(image_path)), "labels")
    label_path = os.path.join(label_dir, stem + ".txt")
    if not os.path.exists(label_path):
        return []
    boxes = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            boxes.append([x1, y1, x2, y2])
    return boxes


def draw_boxes(img: Image.Image, boxes_px: list, scores: list,
               gt_boxes: list = None) -> Image.Image:
    """Draw detected boxes (green/yellow/orange) and optional GT boxes (blue) on a copy of img."""
    out = img.copy()
    draw = ImageDraw.Draw(out)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    # GT boxes in blue
    if gt_boxes:
        for (x1, y1, x2, y2) in gt_boxes:
            for d in range(2):
                draw.rectangle([x1 - d, y1 - d, x2 + d, y2 + d], outline="#4488ff")
        # Legend
        draw.text((3, 3), "GT", fill="#4488ff", font=font)

    # Predicted boxes
    for (x1, y1, x2, y2), score in zip(boxes_px, scores):
        color = _score_color(score)
        for d in range(2):
            draw.rectangle([x1 - d, y1 - d, x2 + d, y2 + d], outline=color)

        label = f"{score:.2f}"
        try:
            bbox = font.getbbox(label)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except AttributeError:
            tw, th = len(label) * 7, 12
        draw.rectangle([x1, y1 - th - 4, x1 + tw + 4, y1], fill=color)
        draw.text((x1 + 2, y1 - th - 2), label, fill="black", font=font)

    return out


def _score_color(score: float) -> str:
    if score >= 0.70:
        return "#00ff00"   # green — high confidence
    if score >= 0.50:
        return "#ffff00"   # yellow — medium
    return "#ff6600"       # orange — low


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

DEFAULT_CKPT = os.path.join(
    SCRIPT_DIR, "logs", "2026.05.27-035854", "qat_best.pth.tar"
)


def parse_args():
    p = argparse.ArgumentParser(description="ai85tinierssdface single-image inference")
    p.add_argument("--image",       required=True,            help="Input image path")
    p.add_argument("--checkpoint",  default=DEFAULT_CKPT,     help="Checkpoint .pth.tar")
    p.add_argument("--out",         default=None,             help="Output image path (default: <stem>_detected.jpg)")
    p.add_argument("--min-score",   type=float, default=0.05, help="Min confidence threshold")
    p.add_argument("--max-overlap", type=float, default=0.50, help="NMS IoU threshold")
    p.add_argument("--top-k",       type=int,   default=500,  help="Max detections")
    p.add_argument("--device",      default="MAX78000",       help="MAX78000 | cpu")
    p.add_argument("--no-qat",      action="store_true",      help="Skip QAT init")
    p.add_argument("--show-gt",     action="store_true",      help="Overlay GT boxes in blue")
    return p.parse_args()


def main():
    args = parse_args()

    # Output path
    if args.out is None:
        stem, _ = os.path.splitext(args.image)
        args.out = stem + "_detected.jpg"

    torch_device = torch.device("cpu")   # MAX78000 sim runs on CPU

    print(f"\n=== ai85tinierssdface inference ===")
    print(f"  Image     : {args.image}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Min score : {args.min_score}")
    print()

    model = load_model(args.checkpoint, use_qat=not args.no_qat,
                       torch_device=torch_device, device_str=args.device)

    orig_img, boxes_px, scores = infer(
        model, args.image,
        min_score=args.min_score,
        max_overlap=args.max_overlap,
        top_k=args.top_k,
        torch_device=torch_device,
    )

    n = len(boxes_px)
    print(f"  Detected {n} face(s)")
    for i, (box, score) in enumerate(zip(boxes_px, scores)):
        x1, y1, x2, y2 = [int(v) for v in box]
        print(f"    [{i+1}] score={score:.3f}  box=({x1},{y1})-({x2},{y2})  "
              f"size={x2-x1}×{y2-y1}px")

    gt_boxes = load_gt_boxes(args.image, *orig_img.size) if args.show_gt else None
    if gt_boxes:
        print(f"  GT boxes: {len(gt_boxes)}")

    annotated = draw_boxes(orig_img, boxes_px, scores, gt_boxes=gt_boxes)
    annotated.save(args.out, quality=95)
    print(f"\n  Saved: {args.out}")

    if n == 0:
        print("\n  No faces above min-score threshold.")
        print("  Try lowering --min-score (e.g. --min-score 0.05) to see weak detections.")


if __name__ == "__main__":
    main()