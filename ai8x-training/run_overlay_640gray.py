#!/usr/bin/env python
"""Run the 640x480 grayscale face detector on an image and overlay detections.

Preprocessing matches WiderFaceSSD640Gray exactly: Resize((480,640)) -> L ->
to_tensor ([0,1], NO ai8x.normalize). Draws predicted boxes (red, with score);
optional GT boxes (green) from a --gt file of normalized x1 y1 x2 y2 per line.

Usage:
  python run_overlay_640gray.py --image IMG.png [--ckpt best.pth.tar] \
      [--qat] [--score 0.30] [--out out.png] [--gt gt.txt]
"""
import argparse
import importlib.util
import os
import sys

import torch
import numpy as np
from PIL import Image, ImageOps
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import ai8x
import devices as dev_mod

H, W = 480, 640
DEFAULT_CKPT = "/mnt/c/Users/Vatsal/model_outputs/640gray_cont/best.pth.tar"  # FP32-cont 68.51


def load_model(ckpt_path, use_qat, device):
    ai8x.set_device(dev_mod.device("MAX78000"), simulate=False, round_avg=False, verbose=False)
    mpath = os.path.join(SCRIPT_DIR, "models", "ai85net-tinierssd-face-640gray.py")
    spec = importlib.util.spec_from_file_location("_m640", mpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.ai85tinierssdface640(
        num_classes=2, num_channels=1, dimensions=(H, W), bias=True,
        weight_bits=None, bias_bits=None, quantize_activation=False, device=str(device),
    ).to(device)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    epoch = ck.get("epoch", 0)
    sd = {k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}
    if use_qat:
        import parse_qat_yaml
        qp = parse_qat_yaml.parse(os.path.join(SCRIPT_DIR, "policies", "qat_policy_facedet.yaml"))
        if epoch >= qp.get("start_epoch", 1):
            ai8x.fuse_bn_layers(model)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if epoch >= qp.get("start_epoch", 1):
            ai8x.initiate_qat(model, qp)
    else:
        missing, unexpected = model.load_state_dict(sd, strict=False)
    ai8x.update_model(model)
    model.eval()
    print(f"  loaded {ckpt_path} (epoch={epoch}, qat={use_qat}); "
          f"missing={len(missing)} unexpected={len(unexpected)}, n_tensors={len(sd)}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--qat", action="store_true", help="checkpoint is a fused QAT (int8) ckpt")
    ap.add_argument("--score", type=float, default=0.30, help="display score threshold")
    ap.add_argument("--nms-score", type=float, default=0.05)
    ap.add_argument("--max-overlap", type=float, default=0.40)
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--gt", default=None, help="optional GT file: normalized x1 y1 x2 y2 per line")
    ap.add_argument("--out", default="/tmp/overlay_640gray.png")
    args = ap.parse_args()

    device = torch.device("cpu")
    model = load_model(args.ckpt, args.qat, device)

    pil = ImageOps.exif_transpose(Image.open(args.image))  # honor camera rotation
    img = T.Resize((H, W))(pil).convert("L")
    x = TF.to_tensor(img).unsqueeze(0).to(device)  # (1,1,480,640) in [0,1]

    with torch.no_grad():
        locs, scores = model(x)
        db, dl, ds = model.detect_objects(locs, scores, min_score=args.nms_score,
                                          max_overlap=args.max_overlap, top_k=args.top_k)
    db, dl, ds = db[0], dl[0], ds[0]
    keep = (dl != 0) & (ds >= args.score)
    pb, psc = db[keep], ds[keep]
    print(f"  detections@score>={args.score}: {len(pb)}  "
          f"(raw foreground above nms-score: {(dl != 0).sum().item()})")
    if len(psc):
        print(f"  top scores: {sorted(psc.tolist(), reverse=True)[:8]}")

    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([]); ax.set_yticks([])

    if args.gt and os.path.exists(args.gt):
        for ln in open(args.gt):
            p = ln.split()
            if len(p) >= 4:
                x1, y1, x2, y2 = [float(v) for v in p[:4]]
                ax.add_patch(patches.Rectangle((x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H,
                             fill=False, edgecolor="lime", lw=2.0))

    for (x1, y1, x2, y2), s in zip(pb.tolist(), psc.tolist()):
        ax.add_patch(patches.Rectangle((x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H,
                     fill=False, edgecolor="red", lw=2.0))
        ax.text(x1 * W, max(0, y1 * H - 3), f"{s:.2f}", color="red", fontsize=9,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.7))

    ax.set_title(f"640gray {'QAT-int8' if args.qat else 'FP32'}  "
                 f"{len(pb)} det @score>={args.score}", fontsize=9)
    fig.tight_layout(pad=0.3)
    fig.savefig(args.out, dpi=100, bbox_inches="tight")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
