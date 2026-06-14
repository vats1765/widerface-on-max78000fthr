# =============================================================================
# Kaggle WiderFace eval notebook — runs eval_widerface_difficulty.py on both
# the FP32 best.pth.tar and the QAT qat_best.pth.tar on a T4 GPU, then prints
# a side-by-side comparison.
#
# Before running:
#   1. Notebook Settings: Accelerator = GPU T4 x1 (or x2), Internet = ON
#   2. Attach BOTH datasets to the notebook (sidebar → Input → Add Data):
#        a. The training bundle dataset (contains ai8x-training/)
#             e.g. vatsaldixit/widerface-on-max
#        b. The checkpoints dataset (contains best.pth.tar AND qat_best.pth.tar)
#             e.g. vatsaldixit/widerface-fp32-best  (after adding qat_best.pth.tar
#             as a new version, both files live here)
#      The slug names below are just documentation hints — the discovery code
#      walks /kaggle/input recursively, so the exact slug doesn't matter as
#      long as the datasets are attached and the expected filenames exist.
# =============================================================================

# ---- USER: edit these (filenames matter; slugs are doc-only) -------------
BUNDLE_SLUG_HINT      = "vatsaldixit/widerface-on-max"    # training bundle
CHECKPOINTS_SLUG_HINT = "vatsaldixit/widerface-fp32-best" # both .pth.tar files
FP32_CKPT_NAME = "best.pth.tar"          # FP32 best (epochs 0-49)
QAT_CKPT_NAME  = "qat_best.pth.tar"      # QAT best  (epochs 50-99)
MODEL_VARIANT  = "v2"                    # v1, v2 (current best 13.22% Easy), v3
EVAL_BATCH     = 64
NMS_SCORE      = 0.05
# --------------------------------------------------------------------------

# %% --- Sanity check + bundle extraction (same as training notebook) -----
import os, sys, subprocess, shutil
from pathlib import Path

print("Python:", sys.version.split()[0])
subprocess.run(["nvidia-smi", "-L"], check=True)

WORK = Path("/kaggle/working")
TRAIN_DIR = WORK / "ai8x-training"


def _find_path(input_root="/kaggle/input"):
    extracted, tarball = None, None
    for dp, dns, fns in os.walk(input_root):
        for d in dns:
            if d == "ai8x-training" and extracted is None:
                extracted = Path(dp) / d
        for f in fns:
            if f == "ai8x_kaggle_bundle.tar.gz" and tarball is None:
                tarball = Path(dp) / f
        if extracted and tarball:
            break
    return extracted, tarball


src_extracted, src_tarball = _find_path()
if TRAIN_DIR.exists():
    print(f"Already mirrored at: {TRAIN_DIR}")
elif src_extracted is not None:
    print(f"Mirroring {src_extracted} -> {TRAIN_DIR} ...")
    shutil.copytree(src_extracted, TRAIN_DIR, symlinks=True)
elif src_tarball is not None:
    print(f"Extracting {src_tarball} ...")
    subprocess.run(["tar", "-xzf", str(src_tarball), "-C", str(WORK)], check=True)
else:
    raise FileNotFoundError(
        f"Training bundle not found under /kaggle/input (expected slug: "
        f"{BUNDLE_SLUG_HINT!r}). Attach it to the notebook via the Input sidebar.")

# %% --- Install deps (subset of training-notebook setup; eval only needs   --
#       distiller-importable env + ai8x + torchmetrics)                     --
SKIP_PACKAGES = {"torch", "torchvision", "torchaudio", "tqdm", "pyffmpeg"}


def collect_requirements(req_paths):
    pkgs, seen = [], set()
    for p in req_paths:
        for raw in Path(p).read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith(("#", "-r ", "-e ")):
                continue
            name = line.split("==")[0].split(">=")[0].split("<=")[0].strip()
            if name in SKIP_PACKAGES or line in seen:
                continue
            seen.add(line)
            pkgs.append(line)
    return pkgs


pkgs = collect_requirements([
    TRAIN_DIR / "requirements-base.txt",
    TRAIN_DIR / "requirements-datasets.txt",
    TRAIN_DIR / "requirements-distiller.txt",
])
print(f"Installing {len(pkgs)} packages ...")
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                "--no-warn-conflicts", *pkgs], check=False)

# Distiller's runtime deps + distiller itself
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                "--no-warn-conflicts",
                "xlsxwriter>=1.2.2", "pydot", "tabulate", "pandas",
                "pretrainedmodels==0.7.4", "scikit-learn>=1.2.0"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                "--no-warn-conflicts", "--no-deps",
                "-e", str(TRAIN_DIR / "distiller")], check=False)

# tqdm force-install (distiller pinned an ancient version)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                "--upgrade", "--force-reinstall", "--no-deps",
                "tqdm>=4.65"], check=True)


# %% --- Apply the same patches the training notebook applied -------------
# Only the ones eval needs: lsb_release (so distiller imports), apply_scales
# (called inside ai8x for QAT models), and the train-style torch.load shim is
# NOT needed because eval_widerface_difficulty.py explicitly passes
# weights_only=False. But apply_scales / update_optimizer are not invoked
# during eval, so we can skip those too — minimum patch set is just lsb_release.

def _patch_distiller_lsb():
    fp = TRAIN_DIR / "distiller" / "distiller" / "apputils" / "execution_env.py"
    if not fp.exists():
        return
    src = fp.read_text()
    OLD = "        logger.debug(\"OS: %s\", lsb_release.get_lsb_information()['DESCRIPTION'])"
    NEW = (
        "        if hasattr(lsb_release, 'get_lsb_information'):\n"
        "            logger.debug(\"OS: %s\", lsb_release.get_lsb_information()['DESCRIPTION'])\n"
        "        elif hasattr(lsb_release, 'get_distro_information'):\n"
        "            logger.debug(\"OS: %s\", lsb_release.get_distro_information().get('DESCRIPTION', 'unknown'))"
    )
    if NEW.split('\n')[0] in src or OLD not in src:
        return
    fp.write_text(src.replace(OLD, NEW))
    print(f"  patched lsb_release in {fp}")


_patch_distiller_lsb()


# %% --- Write the eval script (with v2 + CUDA support) into the tree -----
# The bundle's prepare_upload.sh doesn't include eval_widerface_difficulty.py
# (top-level whitelist). Embed the v2/CUDA-aware version here so the notebook
# is self-contained.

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

eval_path = TRAIN_DIR / "eval_widerface_difficulty.py"
eval_path.write_text(EVAL_SCRIPT)
print(f"Wrote eval script: {eval_path}")


# %% --- Clean orphan images in val/ (defensive) --------------------------
# Some bundle versions include stray *_detected.jpg visualization files that
# have no matching label. WiderFaceSSD.__getitem__ tries to open the missing
# label and crashes the DataLoader worker. Drop any val/images/*.jpg without
# a matching val/labels/*.txt. Idempotent.
val_img_dir = TRAIN_DIR / "datasets" / "widerface" / "val" / "images"
val_lbl_dir = TRAIN_DIR / "datasets" / "widerface" / "val" / "labels"
if val_img_dir.exists() and val_lbl_dir.exists():
    removed = 0
    for img in val_img_dir.glob("*.jpg"):
        if not (val_lbl_dir / (img.stem + ".txt")).exists():
            img.unlink()
            removed += 1
    print(f"val/images orphan cleanup: removed {removed} unmatched .jpg files "
          f"(now {len(list(val_img_dir.glob('*.jpg')))} images, "
          f"{len(list(val_lbl_dir.glob('*.txt')))} labels)")


# %% --- Discover both checkpoints under /kaggle/input ---------------------
def _find_ckpt(name):
    for dp, _dns, fns in os.walk("/kaggle/input"):
        if name in fns:
            return Path(dp) / name
    return None


fp32_path = _find_ckpt(FP32_CKPT_NAME)
qat_path  = _find_ckpt(QAT_CKPT_NAME)
if fp32_path is None:
    raise FileNotFoundError(
        f"Could not find {FP32_CKPT_NAME!r} under /kaggle/input. "
        f"Expected in checkpoints dataset (hint: {CHECKPOINTS_SLUG_HINT!r}). "
        f"Make sure it's attached to the notebook.")
if qat_path is None:
    raise FileNotFoundError(
        f"Could not find {QAT_CKPT_NAME!r} under /kaggle/input. "
        f"Expected in checkpoints dataset (hint: {CHECKPOINTS_SLUG_HINT!r}). "
        f"Upload it as a new dataset version alongside best.pth.tar and reattach.")
print(f"FP32 checkpoint: {fp32_path}")
print(f"QAT  checkpoint: {qat_path}")


# %% --- Run both evals ---------------------------------------------------
import os
os.chdir(str(TRAIN_DIR))


def run_eval(ckpt_path, label, no_qat):
    """Run the eval script as a subprocess; return (easy, medium, hard) %."""
    args = [
        sys.executable, "eval_widerface_difficulty.py",
        "--checkpoint", str(ckpt_path),
        "--model", MODEL_VARIANT,
        "--device", "MAX78000",
        "--batch-size", str(EVAL_BATCH),
        "--nms-score", str(NMS_SCORE),
        "--label", label,
    ]
    if no_qat:
        args.append("--no-qat")
    print(f"\n>>> {label}")
    print(" ".join(args))
    proc = subprocess.Popen(args, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, bufsize=1,
                            universal_newlines=True, cwd=str(TRAIN_DIR))
    result_line = None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if line.startswith("RESULT:"):
            result_line = line.strip()
    proc.wait()
    if proc.returncode != 0 or result_line is None:
        raise RuntimeError(f"eval failed (exit {proc.returncode}) for {label}")
    easy, medium, hard = (float(x) * 100 for x in result_line[len("RESULT:"):].split(","))
    return easy, medium, hard


fp32_easy, fp32_med, fp32_hard = run_eval(fp32_path, "fp32_best", no_qat=True)
qat_easy,  qat_med,  qat_hard  = run_eval(qat_path,  "qat_best",  no_qat=False)


# %% --- Comparison table -------------------------------------------------
def _fmt(v): return f"{v:6.2f} %"
def _delta(a, b):
    d = b - a
    s = f"{d:+.2f} pp"
    return s

print("\n" + "=" * 72)
print(f"  WiderFace mAP@0.5 comparison  (model: ai85tinierssdface{MODEL_VARIANT})")
print("=" * 72)
print(f"  {'Subset':<10}  {'FP32 best':>12}  {'QAT best':>12}  {'Delta (QAT-FP32)':>20}")
print("  " + "-" * 60)
print(f"  {'Easy':<10}  {_fmt(fp32_easy):>12}  {_fmt(qat_easy):>12}  {_delta(fp32_easy, qat_easy):>20}")
print(f"  {'Medium':<10}  {_fmt(fp32_med):>12}  {_fmt(qat_med):>12}  {_delta(fp32_med, qat_med):>20}")
print(f"  {'Hard':<10}  {_fmt(fp32_hard):>12}  {_fmt(qat_hard):>12}  {_delta(fp32_hard, qat_hard):>20}")
print("=" * 72)
print()
print("Interpretation:")
print("  - Positive delta = QAT improved over FP32 (rare but possible).")
print("  - Small negative delta (e.g. -1 to -3 pp) = expected quantization tax.")
print("  - Large negative delta (>5 pp) = QAT didn't converge; revisit qat_policy / LR.")
