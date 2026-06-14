#!/usr/bin/env python3
"""
Run the trained 640x480 GRAYSCALE detector (ai85tinierssdface640) on val images
and show 5 passing + 5 failing cases: grayscale model input with GT (green) +
model prediction (red + score). Ranked by per-image recall (IoU>=0.5, score>=0.3).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "ai8x-training"
sys.path.insert(0, str(TRAIN))

import ai8x  # noqa: E402
import devices as dev_mod  # noqa: E402
from datasets.widerface import WiderFaceSSD640Gray  # noqa: E402
import importlib.util  # noqa: E402

CKPT = "/mnt/c/Users/Vatsal/model_outputs/640gray/best.pth.tar"
DATA = "/tmp/wf640_viz"
SCORE_MIN = 0.30
NMS = {"max_overlap": 0.4, "top_k": 200}


def build_model():
    spec = importlib.util.spec_from_file_location(
        "_m640", str(TRAIN / "models" / "ai85net-tinierssd-face-640gray.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.ai85tinierssdface640(
        num_classes=2, num_channels=1, dimensions=(480, 640), bias=True,
        weight_bits=None, bias_bits=None, quantize_activation=False,
        device="cpu").to("cpu").eval()


def main():
    ai8x.set_device(dev_mod.device("MAX78000"), simulate=False, round_avg=False, verbose=False)
    model = build_model()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded epoch={ck.get('epoch')}  missing={len(missing)} unexpected={len(unexpected)}")

    ds = WiderFaceSSD640Gray(root=DATA, split="val", min_face_h=0.0)
    rows = []
    with torch.no_grad():
        for i in range(len(ds)):
            im, (gt, lb) = ds[i]
            if not (1 <= len(gt) <= 12):       # skip crowds/empties for readability
                continue
            locs, scr = model(im.unsqueeze(0))
            db, dl, dscore = model.detect_objects(locs, scr, min_score=0.05, **NMS)
            db, dl, dscore = db[0], dl[0], dscore[0]
            keep = (dl != 0) & (dscore >= SCORE_MIN)
            pb, psc = db[keep], dscore[keep]
            matched = int((box_iou(gt, pb).max(dim=1).values >= 0.5).sum()) if len(pb) else 0
            recall = matched / len(gt)
            nfp = max(len(pb) - matched, 0)
            rows.append((recall - 0.02 * min(nfp, 10), recall, im, gt, pb, psc))
            if len(rows) >= 80:
                break
    rows.sort(key=lambda r: r[0])
    fails, passes = rows[:5], rows[-5:][::-1]
    print(f"{len(rows)} images scored; "
          f"pass-recall={[round(r[1],2) for r in passes]}  "
          f"fail-recall={[round(r[1],2) for r in fails]}")

    fig, axes = plt.subplots(2, 5, figsize=(16, 7.6))
    for col in range(5):
        for r, (tag, sel) in enumerate([("PASS", passes), ("FAIL", fails)]):
            ax = axes[r, col]; ax.set_xticks([]); ax.set_yticks([])
            if col >= len(sel):
                continue
            _, rc, im, gt, pb, psc = sel[col]
            H, W = im.shape[1], im.shape[2]
            ax.imshow(im[0].numpy(), cmap="gray", vmin=0, vmax=1)
            for x1, y1, x2, y2 in gt.tolist():
                ax.add_patch(patches.Rectangle((x1*W, y1*H), (x2-x1)*W, (y2-y1)*H,
                             fill=False, edgecolor="lime", lw=1.2))
            for (x1, y1, x2, y2), s in zip(pb.tolist(), psc.tolist()):
                ax.add_patch(patches.Rectangle((x1*W, y1*H), (x2-x1)*W, (y2-y1)*H,
                             fill=False, edgecolor="red", lw=1.4))
                ax.text(x1*W, max(0, y1*H-2), f"{s:.2f}", color="red", fontsize=6,
                        bbox=dict(boxstyle="square,pad=0", fc="white", ec="none", alpha=0.6))
            ax.set_title(f"{tag}  recall={rc:.2f}  gt={len(gt)} pred={len(pb)}",
                         fontsize=8, color=("green" if tag == "PASS" else "darkred"))
    fig.suptitle(f"ai85tinierssdface640 (640x480 grayscale, epoch {ck.get('epoch')}, FP32) "
                 f"— TOP=5 passing, BOTTOM=5 failing.\n"
                 f"green = ground truth,  red = model prediction (score>={SCORE_MIN}).", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = ROOT / "facedet640_pass_fail.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
