#!/bin/sh
# finetune_widerface.sh
# ---------------------
# Fine-tune the ADI pretrained ai85tinierssdface on WiderFace (Easy+Medium faces).
#
# Starts from the ADI VGGFace2 QAT checkpoint; uses a low LR to preserve
# already-learned features while adapting to WiderFace multi-face statistics.
#
# Training dataset : widerface_easy_medium (GT filtered to h >= 0.02 ~= Medium)
#   – removes tiny faces the model cannot resolve at 224×168 input
# Validation split : 10% of the training data (held out automatically)
# QAT              : enabled from epoch 0 via qat_policy_facedet_finetune.yaml
#
# Outputs saved to  logs/<timestamp>/
# Expected runtime  : ~30–60 min per epoch on CPU (no GPU available)
#
# Usage:
#   cd ai8x-training && sh scripts/finetune_widerface.sh
#
# Optional extra args are forwarded to train.py, e.g.:
#   sh scripts/finetune_widerface.sh --epochs 20 --batch-size 128

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRAIN_DIR="$(dirname "$SCRIPT_DIR")"
PRETRAINED="${TRAIN_DIR}/../ai8x-synthesis/trained/ai85-facedet-tinierssd-qat8.pth.tar"

echo "=== WiderFace fine-tune ==="
echo "  Pretrained : ${PRETRAINED}"
echo "  Dataset    : widerface_easy_medium (Easy+Medium, h >= 0.02)"
echo "  LR         : 5e-5"
echo "  Epochs     : 15"
echo ""

python "${TRAIN_DIR}/train.py" \
    --deterministic \
    --print-freq 50 \
    --epochs 15 \
    --optimizer Adam \
    --lr 5e-5 \
    --wd 5e-4 \
    --model ai85tinierssdface \
    --use-bias \
    --dataset widerface_easy_medium \
    --data "${TRAIN_DIR}/datasets" \
    --device MAX78000 \
    --obj-detection \
    --obj-detection-params "${TRAIN_DIR}/parameters/obj_detection_params_facedet.yaml" \
    --batch-size 64 \
    --qat-policy "${TRAIN_DIR}/policies/qat_policy_facedet_finetune.yaml" \
    --exp-load-weights-from "${PRETRAINED}" \
    --reset-optimizer \
    --validation-split 0.1 \
    "$@"
