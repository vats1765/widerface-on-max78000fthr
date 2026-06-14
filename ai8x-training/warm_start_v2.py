#
# Warm-start preprocessor for ai85net-tinierssd-face-v2.py
#
# Produces a Distiller-compatible checkpoint where v2 layers are populated
# from the original ai85tinierssdface fine-tuned checkpoint where possible:
#
#   Case 1 — same shape  : copy weights directly  (entire backbone fire1-fire5,
#                          fire8, and other shared layers)
#   Case 2 — wider new   : copy old weights into the first N output slots,
#                          xavier-uniform init the rest  (Phase D widened layers)
#   Case 3 — brand new   : keep fresh xavier init
#                          (loc_fire4, cl_fire4, loc_fire10, cl_fire10)
#
# Important: this script mirrors train.py's model construction sequence
# (ai8x.set_device -> create model -> ai8x.fuse_bn_layers -> ai8x.initiate_qat)
# so the resulting state_dict keys are guaranteed to match what train.py expects
# when loading via apputils.load_lean_checkpoint.
#
# Output checkpoint format follows the official Distiller layout
# (see ai8x-training/distiller/distiller/apputils/checkpoint.py:save_checkpoint).
#
# Usage (run from ai8x-training/):
#   python warm_start_v2.py
#
"""Warm-start preprocessor for ai85net-tinierssd-face-v2.py"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

TRAIN_DIR = Path("/home/vdixit/vdixit_max78k/ai8x-training")
sys.path.insert(0, str(TRAIN_DIR))

import ai8x                                                 # noqa: E402

# Mirror train.py's device setup BEFORE constructing any model.
ai8x.set_device(85, False, True)

from pydoc import locate                                    # noqa: E402

# Source checkpoint: best fine-tuned WiderFace QAT weights (3.99% Easy mAP).
OLD_CKPT = TRAIN_DIR / "logs/2026.05.27-035854/qat_best.pth.tar"

# Output: a warm-started checkpoint loadable with --exp-load-weights-from
# (apputils.load_lean_checkpoint with strict=False).
NEW_CKPT = TRAIN_DIR / "pretrained/ai85tinierssdfacev2_warmstart.pth.tar"
NEW_CKPT.parent.mkdir(parents=True, exist_ok=True)

# QAT policy used during fine-tuning — must match training script's policy
# so initiate_qat() produces the same QAT-wrapped graph here.
QAT_POLICY = {"start_epoch": 0, "weight_bits": 8, "shift_quantile": 0.995}


def warm_start_tensor(old: torch.Tensor, new_shape: torch.Size) -> torch.Tensor:
    """Return a tensor of new_shape containing old in its first matching slice."""
    if old.shape == new_shape:
        return old.clone()

    # Start from a fresh xavier-uniform init (matches PredictionConvolutionsV2's
    # explicit init_conv2d() and torch's default for Conv2d).
    fresh = torch.empty(new_shape)
    if fresh.dim() >= 2:
        nn.init.xavier_uniform_(fresh)
    else:
        nn.init.zeros_(fresh)

    # Copy from old into the matching prefix of every dimension.
    slices = tuple(slice(0, min(o, n)) for o, n in zip(old.shape, new_shape))
    fresh[slices] = old[slices]
    return fresh


def build_v2_qat_model():
    """Construct the v2 model in the same QAT state train.py will use."""
    Model = locate("models.ai85net-tinierssd-face-v2.ai85tinierssdfacev2")
    if Model is None:
        raise RuntimeError(
            "Could not locate ai85tinierssdfacev2 — run this script from ai8x-training/"
        )
    m = Model(num_classes=2, num_channels=3, dimensions=(168, 224),
              bias=True, device="cpu")
    ai8x.fuse_bn_layers(m)
    ai8x.initiate_qat(m, QAT_POLICY)
    return m


def main():
    if not OLD_CKPT.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {OLD_CKPT}")

    print(f"Loading source checkpoint:\n  {OLD_CKPT}")
    ckpt = torch.load(OLD_CKPT, map_location="cpu", weights_only=False)
    sd_old = ckpt["state_dict"]
    old_epoch = ckpt.get("epoch", "?")
    print(f"  Source epoch     : {old_epoch}")
    print(f"  Source keys      : {len(sd_old)}")
    print(f"  Source arch      : {ckpt.get('arch', '?')}")

    print("\nBuilding v2 model (with fuse_bn + initiate_qat)...")
    m_v2 = build_v2_qat_model()
    sd_new = m_v2.state_dict()
    print(f"  Target keys      : {len(sd_new)}")

    print("\nMerging weights:")
    merged = {}
    counts = {"exact": 0, "warm": 0, "fresh": 0}
    warm_layers = []
    fresh_layers = []

    for k, v_new in sd_new.items():
        if k in sd_old:
            v_old = sd_old[k]
            if v_old.shape == v_new.shape:
                merged[k] = v_old.clone()
                counts["exact"] += 1
            else:
                merged[k] = warm_start_tensor(v_old, v_new.shape)
                counts["warm"] += 1
                warm_layers.append(
                    (k, tuple(v_old.shape), tuple(v_new.shape))
                )
        else:
            merged[k] = v_new.clone()
            counts["fresh"] += 1
            fresh_layers.append((k, tuple(v_new.shape)))

    print(f"  Exact match (inherited as-is) : {counts['exact']:3d}")
    print(f"  Warm-started (widened layers) : {counts['warm']:3d}")
    print(f"  Fresh init (new layers)       : {counts['fresh']:3d}")

    if warm_layers:
        print("\nWarm-started layers (old shape -> new shape):")
        for k, o, n in warm_layers:
            print(f"  {k:<60s} {o} -> {n}")

    if fresh_layers:
        print("\nFresh-init layers (no equivalent in source):")
        for k, n in fresh_layers:
            print(f"  {k:<60s} {n}")

    print("\nValidating: load merged state_dict into a fresh v2 model "
          "(strict=True)...")
    m_check = build_v2_qat_model()
    m_check.load_state_dict(merged, strict=True)
    print("  OK")

    print("\nValidating: forward pass on merged model...")
    m_check.eval()
    with torch.no_grad():
        x = torch.randn(1, 3, 224, 168)
        locs, scores = m_check(x)
    print(f"  Locs shape  : {tuple(locs.shape)}  (expect (1, 6230, 4))")
    print(f"  Score shape : {tuple(scores.shape)}  (expect (1, 6230, 2))")

    # Save in the Distiller-compatible checkpoint layout (see
    # distiller/apputils/checkpoint.py:save_checkpoint and load_checkpoint).
    out_ckpt = {
        "arch": "ai85tinierssdfacev2",
        "epoch": 0,
        "state_dict": merged,
        "extras": {
            "best_epoch": 0,
            "best_top1": 0,
            "best_mAP": torch.tensor(0.0),
            "current_top1": 0,
            "current_mAP": torch.tensor(0.0),
        },
    }
    torch.save(out_ckpt, NEW_CKPT)
    print(f"\nSaved warm-start checkpoint:\n  {NEW_CKPT}")
    print("\nTo use during training, pass:")
    print(f"  --exp-load-weights-from {NEW_CKPT}")


if __name__ == "__main__":
    main()
