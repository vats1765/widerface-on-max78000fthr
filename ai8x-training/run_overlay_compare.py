#!/usr/bin/env python
"""Run v2(224 RGB) / 352gray / 640gray face detectors on ONE image and overlay.

Each model uses its OWN training-faithful input pipeline (exif-transpose ->
Resize((H,W)) [-> L] -> to_tensor, [0,1], NO ai8x.normalize). Boxes are
normalized to each model's input frame, so each panel draws that model's own
(resized) view with its predictions. All three are QAT (int8) checkpoints.

Usage: python run_overlay_compare.py --image IMG.jpeg [--score 0.3] [--out out.png]
"""
import argparse, importlib.util, os, sys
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
import ai8x, devices as dev_mod, parse_qat_yaml

CK = "/mnt/c/Users/Vatsal/model_outputs"
MODELS = [
    dict(tag="v2 (224 RGB)", file="ai85net-tinierssd-face-v2.py", factory="ai85tinierssdfacev2",
         ch=3, H=224, W=168, gray=False,
         ckpt="/home/vdixit/vdixit_max78k/v2_best_checkpoint/qat_best.pth.tar"),
    dict(tag="352 gray", file="ai85net-tinierssd-face-352.py", factory="ai85tinierssdface352",
         ch=1, H=256, W=352, gray=True, ckpt=f"{CK}/352gray/qat_best.pth.tar"),
    dict(tag="640 gray", file="ai85net-tinierssd-face-640gray.py", factory="ai85tinierssdface640",
         ch=1, H=480, W=640, gray=True, ckpt=f"{CK}/640gray_cont_QAT/qat_best.pth.tar"),
]
QAT_POLICY = os.path.join(SCRIPT_DIR, "policies", "qat_policy_facedet.yaml")


def build_and_load(cfg, device):
    spec = importlib.util.spec_from_file_location("_m_" + cfg["factory"],
                                                  os.path.join(SCRIPT_DIR, "models", cfg["file"]))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    model = getattr(mod, cfg["factory"])(
        num_classes=2, num_channels=cfg["ch"], dimensions=(cfg["H"], cfg["W"]), bias=True,
        weight_bits=None, bias_bits=None, quantize_activation=False, device=str(device)).to(device)
    ck = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
    epoch = ck.get("epoch", 0)
    sd = {k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}
    qp = parse_qat_yaml.parse(QAT_POLICY)
    if epoch >= qp.get("start_epoch", 1):
        ai8x.fuse_bn_layers(model)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if epoch >= qp.get("start_epoch", 1):
        ai8x.initiate_qat(model, qp)
    ai8x.update_model(model); model.eval()
    return model, epoch, len(missing), len(unexpected)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--score", type=float, default=0.30)
    ap.add_argument("--nms-score", type=float, default=0.05)
    ap.add_argument("--max-overlap", type=float, default=0.40)
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--out", default="/tmp/overlay_compare.png")
    args = ap.parse_args()

    device = torch.device("cpu")
    ai8x.set_device(dev_mod.device("MAX78000"), simulate=False, round_avg=False, verbose=False)
    src = ImageOps.exif_transpose(Image.open(args.image))
    print(f"image display size {src.size} (W,H)")

    fig, axes = plt.subplots(1, len(MODELS), figsize=(5 * len(MODELS), 5))
    for ax, cfg in zip(axes, MODELS):
        H, W = cfg["H"], cfg["W"]
        model, epoch, nm, nu = build_and_load(cfg, device)
        view = T.Resize((H, W))(src)
        view = view.convert("L") if cfg["gray"] else view.convert("RGB")
        x = TF.to_tensor(view).unsqueeze(0).to(device)
        with torch.no_grad():
            locs, scores = model(x)
            db, dl, ds = model.detect_objects(locs, scores, min_score=args.nms_score,
                                              max_overlap=args.max_overlap, top_k=args.top_k)
        db, dl, ds = db[0], dl[0], ds[0]
        keep = (dl != 0) & (ds >= args.score)
        pb, psc = db[keep], ds[keep]
        tops = sorted(psc.tolist(), reverse=True)[:8]
        print(f"  {cfg['tag']:12s} ep{epoch} miss{nm}/unexp{nu}  "
              f"det@{args.score}={len(pb):3d}  top={[round(t,2) for t in tops]}")

        if cfg["gray"]:
            ax.imshow(np.asarray(view), cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(np.asarray(view))
        ax.set_xticks([]); ax.set_yticks([])
        for (x1, y1, x2, y2), s in zip(pb.tolist(), psc.tolist()):
            ax.add_patch(patches.Rectangle((x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H,
                         fill=False, edgecolor="red", lw=1.8))
            ax.text(x1 * W, max(0, y1 * H - 2), f"{s:.2f}", color="red", fontsize=7,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.7))
        ax.set_title(f"{cfg['tag']}  ({W}x{H})\n{len(pb)} det @score>={args.score}", fontsize=10)

    fig.suptitle(f"QAT int8 detectors on {os.path.basename(args.image)}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(args.out, dpi=110, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
