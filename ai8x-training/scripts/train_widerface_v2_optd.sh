#!/bin/sh
# train_widerface_v2_optd.sh
# --------------------------
# Train the Option D 20-layer v2 face detector from the warmstart checkpoint.
#
# Architecture (ai85tinierssdfacev2, see ai85net-tinierssd-face-v2.py):
#   - 4 detection scales: fire4 (56x42), fire9 (28x21), fire10 (14x10),
#     conv12_2 (7x5) -> 6,230 priors total
#   - Phase A widening (fire6 96 ch, fire7 128 ch) + Phase D (fire9/10 48 ch)
#   - Maxpool moved from fire9 to fire5 so widened layers fit per-instance
#     memory at 28x21 spatial dims (Option D)
#
# Dataset:
#   widerface_aug -- FULL training set (12,880 imgs), NO face-height filter,
#   so Easy + Medium + Hard subsets are all included. We deliberately train on
#   Hard faces because (a) the new 4-scale arch + fire10 head + mosaic aug were
#   designed for exactly this case, and (b) MultiBoxLoss naturally ignores
#   sub-anchor-size faces during positive matching, so untrainable annotations
#   contribute only background signal.
#
# Augmentation pipeline (in datasets/widerface.py):
#   - Mosaic-4 (p=0.5)
#   - SSD random_expand (p=0.5, zoom-out)
#   - SSD random_crop (p=0.5, zoom-in with IoU constraint)
#   - hflip (p=0.5)
#   - RandomCLAHE (p=0.3, replaces RandomEqualize)
#   - RandomAdjustSharpness, ColorJitter, RandomGrayscale, RandomGaussianBlur
#
# Expected runtime: CPU ~70 min/epoch x 30 epochs ~= 35 hours.
# Use --epochs N to run a shorter smoke test.
#
# Usage:
#   sh scripts/train_widerface_v2_optd.sh                    # full 30 epochs
#   sh scripts/train_widerface_v2_optd.sh --epochs 1         # smoke test
#   sh scripts/train_widerface_v2_optd.sh --epochs 2 --batch-size 16

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRAIN_DIR="$(dirname "$SCRIPT_DIR")"

INIT_CKPT="${TRAIN_DIR}/pretrained/ai85tinierssdfacev2_warmstart.pth.tar"

if [ ! -f "${INIT_CKPT}" ]; then
    echo "ERROR: warmstart checkpoint not found: ${INIT_CKPT}"
    echo "  Run warm_start_v2.py first to build it."
    exit 1
fi

echo "=== WiderFace v2 Option D training ==="
echo "  Model        : ai85tinierssdfacev2 (20 layers, 4-scale)"
echo "  Warmstart    : ${INIT_CKPT}"
echo "  Dataset      : widerface_aug (FULL set: Easy + Medium + Hard, no filter)"
echo "  Augmentation : mosaic + SSD expand + crop + CLAHE + photometric"
echo "  LR           : FLAT differential (no decay, no warmup)"
echo "                   backbone = 3e-4 constant for all 30 epochs"
echo "                   heads    = 1e-3 constant for all 30 epochs (3.33x mult)"
echo "  Epochs       : 30"
echo ""

python "${TRAIN_DIR}/train.py" \
    --deterministic \
    --print-freq 50 \
    --epochs 30 \
    --optimizer Adam \
    --lr 3e-4 \
    --head-lr-mult 3.33 \
    --wd 5e-4 \
    --model ai85tinierssdfacev2 \
    --use-bias \
    --dataset widerface_aug \
    --data "${TRAIN_DIR}/datasets" \
    --device MAX78000 \
    --obj-detection \
    --obj-detection-params "${TRAIN_DIR}/parameters/obj_detection_params_facedet.yaml" \
    --batch-size 32 \
    --qat-policy "${TRAIN_DIR}/policies/qat_policy_facedet_finetune.yaml" \
    --exp-load-weights-from "${INIT_CKPT}" \
    --reset-optimizer \
    --validation-split 0.1 \
    "$@"
