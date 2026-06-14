#!/bin/sh
# finetune_widerface_phase_a.sh
# -----------------------------
# Phase A: higher-LR fine-tune with augmentation on WiderFace Easy+Medium.
#
# What changed vs the original finetune_widerface.sh:
#   - LR 5e-5 → 1e-4      (stronger gradient signal to rewire backbone)
#   - Epochs 15 → 30       (more time to converge on WiderFace distribution)
#   - Dataset: widerface_easy_medium_aug  (same face filter + flip + colour jitter)
#   - Starting from the KD v2 epoch-1 checkpoint (best distilled weights so far)
#
# Augmentations (all training-side only, no hardware/synthesis impact):
#   - RandomHorizontalFlip(p=0.5) with correct box coordinate reflection
#   - ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1)
#
# Expected runtime on CPU: ~50 min/epoch × 30 epochs ≈ 25 hours.
# Use --epochs N to run a shorter smoke test.
#
# Usage (run from ai8x-training/):
#   sh scripts/finetune_widerface_phase_a.sh            # full 30-epoch run
#   sh scripts/finetune_widerface_phase_a.sh --epochs 2 # smoke test

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRAIN_DIR="$(dirname "$SCRIPT_DIR")"

# Best checkpoint from KD v2 run (epoch 1, properly scaled distillation)
INIT_CKPT="${TRAIN_DIR}/logs/2026.05.29-123743/qat_best.pth.tar"

if [ ! -f "${INIT_CKPT}" ]; then
    echo "ERROR: starting checkpoint not found: ${INIT_CKPT}"
    echo "Fall back to original fine-tuned checkpoint:"
    INIT_CKPT="${TRAIN_DIR}/logs/2026.05.27-035854/qat_best.pth.tar"
    echo "  ${INIT_CKPT}"
    if [ ! -f "${INIT_CKPT}" ]; then
        echo "ERROR: fallback checkpoint also not found. Aborting."
        exit 1
    fi
fi

echo "=== WiderFace Phase A fine-tune ==="
echo "  Starting checkpoint : ${INIT_CKPT}"
echo "  Dataset             : widerface_easy_medium_aug (flip + colour jitter)"
echo "  LR                  : 1e-4 (3x higher than KD run)"
echo "  Epochs              : 30"
echo ""

python "${TRAIN_DIR}/train.py" \
    --deterministic \
    --print-freq 50 \
    --epochs 30 \
    --optimizer Adam \
    --lr 1e-4 \
    --wd 5e-4 \
    --model ai85tinierssdface \
    --use-bias \
    --dataset widerface_easy_medium_aug \
    --data "${TRAIN_DIR}/datasets" \
    --device MAX78000 \
    --obj-detection \
    --obj-detection-params "${TRAIN_DIR}/parameters/obj_detection_params_facedet.yaml" \
    --batch-size 32 \
    --qat-policy "${TRAIN_DIR}/policies/qat_policy_facedet_finetune.yaml" \
    --compress "${TRAIN_DIR}/policies/schedule-widerface-phase_a.yaml" \
    --exp-load-weights-from "${INIT_CKPT}" \
    --reset-optimizer \
    --validation-split 0.1 \
    "$@"
