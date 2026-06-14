#!/usr/bin/env python3
"""
Show EXACTLY what tensors the network receives, using the real WiderFaceSSD
dataset class on the 224-direct data (datasets/widerface_224).

Two paths:
  TRAIN (widerface_aug, augment=True): resize 224x168 -> mosaic(0.5) / SSD
      expand+crop -> CLAHE/sharpness/colorjitter/grayscale/blur/motionblur ->
      to_tensor -> CutOut(RandomErasing).  THIS is what the running job feeds in.
  VAL (augment=False): just resize 224x168 -> to_tensor.  Inference path.

Each rendered image is the actual [3,224,168] tensor de-tensored back to RGB
([0,1], no Normalize in the dataset), with ground-truth boxes drawn.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ai8x-training"))
import datasets.widerface as wf  # noqa: E402
from datasets.widerface import WiderFaceSSD  # noqa: E402

# Local-only fix: this venv's numpy/torchvision overflows on negative hue in
# ColorJitter. The Kaggle run doesn't (newer versions). Drop just the hue term
# for the local render; every other aug stays exactly as the job applies it.
wf._COLOR_JITTER = T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.0)

DATA_ROOT = str(ROOT / "ai8x-training" / "datasets" / "widerface_224")


def show(ax, sample, title):
    img, (boxes_xyxy, labels) = sample
    # img: [3, H, W] float in [0,1]  -> HWC for imshow
    npimg = img.permute(1, 2, 0).clamp(0, 1).numpy()
    H, W = img.shape[1], img.shape[2]
    ax.imshow(npimg)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    for (x1, y1, x2, y2) in boxes_xyxy.tolist():
        ax.add_patch(patches.Rectangle(
            (x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H,
            fill=False, edgecolor="lime", linewidth=0.8))
    return W, H


def main():
    torch.manual_seed(0)  # reproducible sampling of the random augs
    import random
    random.seed(0)

    # Training dataset -- full widerface_aug pipeline (what the job feeds in).
    train_ds = WiderFaceSSD(root=DATA_ROOT, split="train", augment=True,
                            mosaic_prob=0.5, expand_prob=0.5, crop_prob=0.5)
    # Val dataset -- clean resize only (inference path).
    val_ds = WiderFaceSSD(root=DATA_ROOT, split="val")

    print(f"train samples: {len(train_ds)}  val samples: {len(val_ds)}")

    # 6 training samples (captures mosaic / crop / photometric variety) + 2 val.
    train_idxs = [0, 1, 2, 5, 9, 13]
    val_idxs = [0, 7]

    fig, axes = plt.subplots(2, 4, figsize=(12, 7.2))
    flat = axes.flatten()

    for k, idx in enumerate(train_idxs):
        s = train_ds[idx]
        W, H = show(flat[k], s, f"TRAIN[{idx}] aug  {s[0].shape[2]}x{s[0].shape[1]}  "
                                 f"{len(s[1][0])} faces")

    for j, idx in enumerate(val_idxs):
        s = val_ds[idx]
        show(flat[len(train_idxs) + j], s,
             f"VAL[{idx}] clean  {s[0].shape[2]}x{s[0].shape[1]}  {len(s[1][0])} faces")

    fig.suptitle(
        "Actual network input tensors (3x224x168) from the 224-direct data.\n"
        "TRAIN = widerface_aug (mosaic / SSD crop+expand / CLAHE / colorjitter / "
        "grayscale / blur / motion-blur / CutOut).  VAL = resize only.\n"
        "Green = ground-truth boxes (travel with the augmentation).", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = ROOT / "model_input_examples.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
