"""
eval_widerface_difficulty.py
----------------------------
Stand-alone WiderFace difficulty evaluation for ai85tinierssdface checkpoints.

Computes mAP@0.5 for three difficulty levels (approximated by face height):
  Easy   – faces with normalised height >= 0.05  (~40 px before resize)
  Medium – faces with normalised height >= 0.02  (~16 px before resize)
  Hard   – all faces

NOTE: train.py's _validate() concatenates all batch images into a single
"image" for torchmetrics, which breaks WiderFace mAP (yields 0).
This script does the correct per-image accumulation.

Usage (run from ai8x-training/):
  python eval_widerface_difficulty.py --checkpoint <path> [options]

Options:
  --checkpoint   Path to .pth.tar checkpoint (required)
  --data         Root data directory (must contain widerface/), default: datasets
  --batch-size   Inference batch size, default: 64
  --nms-score    Min NMS confidence threshold, default: 0.30
  --device       MAX78000 | MAX78002 | cpu, default: MAX78000
  --no-qat       Skip BN-fusion / QAT init (for plain float checkpoints)
  --label        Short tag printed in the results table
"""

import argparse
import importlib.util
import os
import sys

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision

# ---------------------------------------------------------------------------
# Path: script must be run from / relative to ai8x-training/
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ai8x                               # noqa: E402  (needs SCRIPT_DIR in path)
import devices as dev_mod                 # noqa: E402
import parse_qat_yaml                     # noqa: E402
from datasets.widerface import (WiderFaceSSD, WiderFaceSSD160,  # noqa: E402
                                WiderFaceSSDEResFD, collate_fn)

# ---- load the hyphenated model file(s) via importlib ----
_MODEL_FILES = {
    "v1": ("ai85net-tinierssd-face.py",    "ai85tinierssdface"),
    "v2": ("ai85net-tinierssd-face-v2.py", "ai85tinierssdfacev2"),
    "v3": ("ai85net-tinierssd-face-v3.py", "ai85tinierssdfacev3"),
    "eresfd32": ("ai85net-eresfd-lite32.py", "ai85eresfdlite32"),
}
# eresfd32 is now LANDSCAPE 224x160 (W=224, H=160) -> use the WiderFaceSSDEResFD val.
_LANDSCAPE_VARIANTS = {"eresfd32"}

def _load_model_factory(variant):
    fname, factory_name = _MODEL_FILES[variant]
    path = os.path.join(SCRIPT_DIR, "models", fname)
    spec = importlib.util.spec_from_file_location(f"_facedet_model_{variant}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_facedet_model_{variant}"] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, factory_name)

QAT_POLICY_FILE = os.path.join(SCRIPT_DIR, "policies", "qat_policy_facedet.yaml")
# WiderFace can have 100+ faces per image; use relaxed NMS for evaluation
NMS_PARAMS = {"max_overlap": 0.5, "top_k": 500}

EASY_MIN_H   = 0.05
MEDIUM_MIN_H = 0.02


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def build_model(torch_device, variant="v1"):
    """Create face-detector in (float) mode; QAT is applied after BN fusion."""
    factory = _load_model_factory(variant)
    return factory(
        num_classes=2,
        num_channels=3,
        dimensions=(168, 224),
        bias=True,
        weight_bits=None,
        bias_bits=None,
        quantize_activation=False,
        device=str(torch_device),
    ).to(torch_device)


def load_checkpoint(model, ckpt_path: str, use_qat: bool, torch_device):
    """Load weights; fuse BN and init QAT if the checkpoint is a QAT checkpoint."""
    ckpt = torch.load(ckpt_path,
                      map_location=lambda storage, loc: storage,
                      weights_only=False)
    epoch = ckpt.get("epoch", 0)

    qat_policy = parse_qat_yaml.parse(QAT_POLICY_FILE) if use_qat else {}

    if use_qat and epoch >= qat_policy.get("start_epoch", 1):
        ai8x.fuse_bn_layers(model)

    # Strip optional DataParallel "module." prefix
    sd = {k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  [warn] missing keys: {missing[:5]} …")

    if use_qat and epoch >= qat_policy.get("start_epoch", 1):
        ai8x.initiate_qat(model, qat_policy)

    ai8x.update_model(model)
    model.eval()

    extras = ckpt.get("extras", {})
    saved_map = extras.get("best_mAP", extras.get("current_mAP", None))
    if isinstance(saved_map, float):
        print(f"  Loaded: epoch={epoch}, saved_mAP={saved_map:.4f}")
    else:
        print(f"  Loaded: epoch={epoch}")

    return model


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def filter_gt_by_height(boxes_xyxy: torch.Tensor,
                        labels: torch.Tensor,
                        min_h: float):
    """Keep only GT boxes whose normalised height >= min_h."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy, labels
    heights = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    mask = heights >= min_h
    return boxes_xyxy[mask], labels[mask]


def run_evaluation(model, data_loader, nms_score: float,
                   torch_device, label: str):
    """
    Correct per-image mAP computation for Easy, Medium, Hard difficulty.

    Three MeanAveragePrecision accumulators receive (preds, gt) per IMAGE,
    with GT filtered to the appropriate face-size subset for each difficulty.
    """
    # Allow up to 500 detections per image (WiderFace can have 100+ GT faces)
    _map_kwargs = dict(
        box_format="xyxy", iou_type="bbox",
        iou_thresholds=[0.5],
        max_detection_thresholds=[1, 10, 500],
    )
    calc_easy   = MeanAveragePrecision(**_map_kwargs).to(torch_device)
    calc_medium = MeanAveragePrecision(**_map_kwargs).to(torch_device)
    calc_hard   = MeanAveragePrecision(**_map_kwargs).to(torch_device)
    for c in (calc_easy, calc_medium, calc_hard):
        c.warn_on_many_detections = False

    total = len(data_loader.dataset)
    print(f"  Evaluating {label}: {total} images, nms_score={nms_score}")

    with torch.no_grad():
        for batch_idx, (imgs, targets) in enumerate(data_loader):
            imgs = imgs.to(torch_device)
            locs, scores = model(imgs)

            det_boxes_b, det_labels_b, det_scores_b = model.detect_objects(
                locs, scores,
                min_score=nms_score,
                **NMS_PARAMS,
            )

            for i, (gt_boxes, gt_labels) in enumerate(targets):
                gt_boxes_d  = gt_boxes.to(torch_device)
                # torchmetrics expects 0-indexed class labels
                gt_labels_d = (gt_labels - 1).to(torch_device)

                db = det_boxes_b[i].to(torch_device)
                dl = (det_labels_b[i] - 1).to(torch_device)
                ds = det_scores_b[i].to(torch_device)

                # Remove background-only detector outputs (label == -1 after shift)
                fg = dl >= 0
                db, dl, ds = db[fg], dl[fg], ds[fg]

                pred = [{"boxes": db, "scores": ds, "labels": dl}]

                # Hard: all GT faces
                calc_hard.update(pred, [{"boxes": gt_boxes_d, "labels": gt_labels_d}])

                # Medium: GT faces with h >= MEDIUM_MIN_H
                mb, ml = filter_gt_by_height(gt_boxes_d, gt_labels_d, MEDIUM_MIN_H)
                calc_medium.update(pred, [{"boxes": mb, "labels": ml}])

                # Easy: GT faces with h >= EASY_MIN_H
                eb, el = filter_gt_by_height(gt_boxes_d, gt_labels_d, EASY_MIN_H)
                calc_easy.update(pred, [{"boxes": eb, "labels": el}])

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(data_loader):
                done = min((batch_idx + 1) * data_loader.batch_size, total)
                print(f"    {done}/{total}", end="\r", flush=True)

    print()
    return (calc_easy.compute()["map_50"].item(),
            calc_medium.compute()["map_50"].item(),
            calc_hard.compute()["map_50"].item())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="WiderFace Easy/Medium/Hard mAP@0.5 evaluation")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to .pth.tar checkpoint")
    parser.add_argument("--data", default="datasets",
                        help="Root data directory (must contain widerface/)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--nms-score", type=float, default=0.05,
                        help="NMS min confidence score (lower = more recall for mAP)")
    parser.add_argument("--device", default="MAX78000",
                        choices=["MAX78000", "MAX78002", "cpu"])
    parser.add_argument("--no-qat", action="store_true",
                        help="Skip BN-fusion / QAT init (plain float checkpoint)")
    parser.add_argument("--label", default=None,
                        help="Short label for the results table")
    parser.add_argument("--model", default="v1",
                        choices=["v1", "v2", "v3", "eresfd32"],
                        help="v1=ai85tinierssdface, v2=ai85tinierssdfacev2, "
                             "v3=ai85tinierssdfacev3, "
                             "eresfd32=ai85eresfdlite32 (224x160 input)")
    args = parser.parse_args()

    # ---------- device setup ----------
    if args.device != "cpu":
        dev_num = dev_mod.device(args.device)
        ai8x.set_device(dev_num, simulate=False, round_avg=False, verbose=True)
    # MAX78000/2 is the quantization config; tensors still run on cuda/cpu.
    # Use CUDA when available — FP32 eval (no-QAT) is ~20x slower on CPU
    # because BN layers stay attached AND OutputShiftLimit runs torch.quantile
    # per layer per forward.
    torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Torch device: {torch_device}")

    # ---------- model ----------
    print(f"\n=== Model setup (variant={args.model}) ===")
    model = build_model(torch_device, variant=args.model)
    model = load_checkpoint(model, args.checkpoint,
                             use_qat=not args.no_qat,
                             torch_device=torch_device)

    # ---------- dataset ----------
    val_root = os.path.join(args.data, "widerface")
    _ds_cls = WiderFaceSSDEResFD if args.model in _LANDSCAPE_VARIANTS else WiderFaceSSD
    val_ds = _ds_cls(root=val_root, split="val", min_face_h=0.0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=2,
                            collate_fn=collate_fn)

    # ---------- run ----------
    label = args.label or os.path.basename(args.checkpoint)
    easy, medium, hard = run_evaluation(
        model, val_loader, args.nms_score, torch_device, label)

    # ---------- print results ----------
    sep = "=" * 58
    print(f"\n{sep}")
    print(f"  WiderFace mAP@0.5 — {label}")
    print(sep)
    print(f"  Easy   (h >= {EASY_MIN_H:.2f}):  {easy   * 100:6.2f} %")
    print(f"  Medium (h >= {MEDIUM_MIN_H:.2f}):  {medium * 100:6.2f} %")
    print(f"  Hard   (all faces):  {hard   * 100:6.2f} %")
    print(sep)

    # Machine-parseable line for run_widerface_benchmark.sh
    print(f"RESULT:{easy:.6f},{medium:.6f},{hard:.6f}")

    return easy, medium, hard


if __name__ == "__main__":
    main()
