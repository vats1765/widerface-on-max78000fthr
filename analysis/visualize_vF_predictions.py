#!/usr/bin/env python3
"""
Run the Variant F checkpoint on clean val images and draw the model's detections
(red + score) against ground truth (green). FP32 checkpoint -> no QAT/BN fusion.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "ai8x-training"
sys.path.insert(0, str(TRAIN))

import ai8x  # noqa: E402
import devices as dev_mod  # noqa: E402
# import the embedded helpers from the eval script
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("evalmod", str(TRAIN / "eval_widerface_difficulty.py"))
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

from datasets.widerface import WiderFaceSSD  # noqa: E402

CKPT = "/mnt/c/Users/Vatsal Dixit/Downloads/checkpoint_vF/best.pth.tar"
DATA = str(TRAIN / "datasets" / "widerface_224")
MIN_SCORE = 0.05           # low floor; we then keep only the TOP-K most confident
TOPK_SHOW = 12             # draw only the model's 12 highest-score detections
NMS = {"max_overlap": 0.45, "top_k": 200}


def main():
    ai8x.set_device(dev_mod.device("MAX78000"), simulate=False, round_avg=False, verbose=False)
    dev = torch.device("cpu")
    model = ev.build_model(dev, variant="v2")
    model = ev.load_checkpoint(model, CKPT, use_qat=False, torch_device=dev)  # FP32

    ds = WiderFaceSSD(root=DATA, split="val", min_face_h=0.0)
    idxs = [0, 5, 12, 30, 60, 120]      # spread of val images
    fig, axes = plt.subplots(2, 3, figsize=(11, 11))
    flat = axes.flatten()

    for ax, idx in zip(flat, idxs):
        img, (gt_boxes, gt_labels) = ds[idx]
        H, W = img.shape[1], img.shape[2]
        with torch.no_grad():
            locs, scores = model(img.unsqueeze(0).to(dev))
            det_b, det_l, det_s = model.detect_objects(
                locs, scores, min_score=MIN_SCORE, **NMS)
        db, dl, dscore = det_b[0], det_l[0], det_s[0]

        ax.imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_xticks([]); ax.set_yticks([])
        # ground truth (green)
        for x1, y1, x2, y2 in gt_boxes.tolist():
            ax.add_patch(patches.Rectangle((x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H,
                                           fill=False, edgecolor="lime", lw=0.8))
        # predictions (red) -- skip background sentinel, keep only TOP-K by score
        preds = [((x1, y1, x2, y2), sc) for (x1, y1, x2, y2), lab, sc
                 in zip(db.tolist(), dl.tolist(), dscore.tolist()) if int(lab) != 0]
        preds.sort(key=lambda e: e[1], reverse=True)
        total_pred = len(preds)
        maxsc = preds[0][1] if preds else 0.0
        for (x1, y1, x2, y2), sc in preds[:TOPK_SHOW]:
            ax.add_patch(patches.Rectangle((x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H,
                                           fill=False, edgecolor="red", lw=1.3))
            ax.text(x1 * W, max(0, y1 * H - 2), f"{sc:.2f}", color="red", fontsize=6,
                    bbox=dict(boxstyle="square,pad=0", fc="white", ec="none", alpha=0.6))
        ax.set_title(f"val[{idx}]  GT={len(gt_boxes)}  total_pred={total_pred}  "
                     f"top{TOPK_SHOW} shown, max={maxsc:.2f}", fontsize=7.5)

    fig.suptitle(f"Variant F (epoch 22, FP32) detections on clean val images.\n"
                 f"green = ground truth,  red = model prediction (with score).", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = ROOT / "vF_predictions.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
