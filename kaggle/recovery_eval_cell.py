# =============================================================================
# RECOVERY EVAL CELL -- paste at the BOTTOM of a still-running/finished training
# notebook (Variant A or B) and run it. It writes the eval script (omitted from
# the bundle) into the tree and runs the AUTHORITATIVE Easy/Medium/Hard mAP@0.5
# on the latest best.pth.tar in /kaggle/working/logs. Gets the number BEFORE the
# session dies. Requires the earlier cells to have run (TRAIN_DIR exists).
# =============================================================================
import glob, os, sys, subprocess
from pathlib import Path

TRAIN_DIR = Path("/kaggle/working/ai8x-training")

EVAL_SCRIPT = r'''"""eval_widerface_difficulty.py — embedded by kaggle_eval_notebook.py"""
import argparse, importlib.util, os, sys
import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ai8x
import devices as dev_mod
import parse_qat_yaml
from datasets.widerface import WiderFaceSSD, collate_fn

_MODEL_FILES = {
    "v1": ("ai85net-tinierssd-face.py",    "ai85tinierssdface"),
    "v2": ("ai85net-tinierssd-face-v2.py", "ai85tinierssdfacev2"),
    "v3": ("ai85net-tinierssd-face-v3.py", "ai85tinierssdfacev3"),
}

def _load_model_factory(variant):
    fname, factory_name = _MODEL_FILES[variant]
    path = os.path.join(SCRIPT_DIR, "models", fname)
    spec = importlib.util.spec_from_file_location(f"_facedet_model_{variant}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_facedet_model_{variant}"] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, factory_name)

QAT_POLICY_FILE = os.path.join(SCRIPT_DIR, "policies", "qat_policy_facedet.yaml")
NMS_PARAMS = {"max_overlap": 0.5, "top_k": 500}
EASY_MIN_H   = 0.05
MEDIUM_MIN_H = 0.02


def build_model(torch_device, variant):
    factory = _load_model_factory(variant)
    return factory(
        num_classes=2, num_channels=3, dimensions=(168, 224),
        bias=True, weight_bits=None, bias_bits=None,
        quantize_activation=False, device=str(torch_device),
    ).to(torch_device)


def load_checkpoint(model, ckpt_path, use_qat, torch_device):
    ckpt = torch.load(ckpt_path, map_location=lambda s, l: s, weights_only=False)
    epoch = ckpt.get("epoch", 0)
    qat_policy = parse_qat_yaml.parse(QAT_POLICY_FILE) if use_qat else {}

    if use_qat and epoch >= qat_policy.get("start_epoch", 1):
        ai8x.fuse_bn_layers(model)

    sd = {k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    missing, _ = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  [warn] missing keys: {missing[:5]} ...")

    if use_qat and epoch >= qat_policy.get("start_epoch", 1):
        ai8x.initiate_qat(model, qat_policy)

    ai8x.update_model(model)
    model.eval()
    print(f"  Loaded: epoch={epoch}")
    return model


def filter_gt_by_height(boxes_xyxy, labels, min_h):
    if len(boxes_xyxy) == 0:
        return boxes_xyxy, labels
    heights = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    mask = heights >= min_h
    return boxes_xyxy[mask], labels[mask]


def run_evaluation(model, data_loader, nms_score, torch_device, label):
    _map_kwargs = dict(box_format="xyxy", iou_type="bbox",
                       iou_thresholds=[0.5],
                       max_detection_thresholds=[1, 10, 500])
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
            det_b, lbl_b, scr_b = model.detect_objects(
                locs, scores, min_score=nms_score, **NMS_PARAMS)
            for i, (gt_boxes, gt_labels) in enumerate(targets):
                gt_boxes_d  = gt_boxes.to(torch_device)
                gt_labels_d = (gt_labels - 1).to(torch_device)
                db = det_b[i].to(torch_device)
                dl = (lbl_b[i] - 1).to(torch_device)
                ds = scr_b[i].to(torch_device)
                fg = dl >= 0
                db, dl, ds = db[fg], dl[fg], ds[fg]
                pred = [{"boxes": db, "scores": ds, "labels": dl}]
                calc_hard.update(pred, [{"boxes": gt_boxes_d, "labels": gt_labels_d}])
                mb, ml = filter_gt_by_height(gt_boxes_d, gt_labels_d, MEDIUM_MIN_H)
                calc_medium.update(pred, [{"boxes": mb, "labels": ml}])
                eb, el = filter_gt_by_height(gt_boxes_d, gt_labels_d, EASY_MIN_H)
                calc_easy.update(pred, [{"boxes": eb, "labels": el}])
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(data_loader):
                done = min((batch_idx + 1) * data_loader.batch_size, total)
                print(f"    {done}/{total}", flush=True)

    return (calc_easy.compute()["map_50"].item(),
            calc_medium.compute()["map_50"].item(),
            calc_hard.compute()["map_50"].item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="datasets")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--nms-score", type=float, default=0.05)
    p.add_argument("--device", default="MAX78000",
                   choices=["MAX78000", "MAX78002", "cpu"])
    p.add_argument("--no-qat", action="store_true")
    p.add_argument("--label", default=None)
    p.add_argument("--model", default="v1", choices=["v1", "v2", "v3"])
    args = p.parse_args()

    if args.device != "cpu":
        dev_num = dev_mod.device(args.device)
        ai8x.set_device(dev_num, simulate=False, round_avg=False, verbose=True)
    torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Torch device: {torch_device}")

    print(f"\n=== Model setup (variant={args.model}) ===")
    model = build_model(torch_device, variant=args.model)
    model = load_checkpoint(model, args.checkpoint,
                            use_qat=not args.no_qat,
                            torch_device=torch_device)

    val_root = os.path.join(args.data, "widerface")
    val_ds = WiderFaceSSD(root=val_root, split="val", min_face_h=0.0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=2,
                            collate_fn=collate_fn)

    label = args.label or os.path.basename(args.checkpoint)
    easy, medium, hard = run_evaluation(
        model, val_loader, args.nms_score, torch_device, label)

    sep = "=" * 58
    print(f"\n{sep}\n  WiderFace mAP@0.5 -- {label}\n{sep}")
    print(f"  Easy   (h >= {EASY_MIN_H:.2f}):  {easy   * 100:6.2f} %")
    print(f"  Medium (h >= {MEDIUM_MIN_H:.2f}):  {medium * 100:6.2f} %")
    print(f"  Hard   (all faces):  {hard   * 100:6.2f} %\n{sep}")
    print(f"RESULT:{easy:.6f},{medium:.6f},{hard:.6f}")


if __name__ == "__main__":
    main()
'''

(TRAIN_DIR / "eval_widerface_difficulty.py").write_text(EVAL_SCRIPT)
print("Wrote eval script ->", TRAIN_DIR / "eval_widerface_difficulty.py")

ckpts = sorted(glob.glob("/kaggle/working/logs/**/best.pth.tar", recursive=True)
               + glob.glob("/kaggle/working/logs/**/qat_best.pth.tar", recursive=True),
               key=os.path.getmtime, reverse=True)
assert ckpts, "No best.pth.tar found under /kaggle/working/logs -- did training save one?"
best_ckpt = ckpts[0]
print("Evaluating latest checkpoint:", best_ckpt, flush=True)

subprocess.run([sys.executable, "eval_widerface_difficulty.py",
    "--checkpoint", best_ckpt, "--model", "v2",
    "--data", f"{TRAIN_DIR}/datasets", "--device", "MAX78000",
    "--no-qat", "--nms-score", "0.05", "--label", "recovery_eval"],
    cwd=str(TRAIN_DIR))
