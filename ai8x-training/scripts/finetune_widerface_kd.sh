#!/bin/sh
# finetune_widerface_kd.sh
# ------------------------
# Knowledge-distillation fine-tune of ai85tinierssdface on WiderFace using
# RetinaFace-MobileNet0.25 as the teacher.
#
# Structure adapted from scripts/train_faceid_112.sh — the only official KD
# example in ai8x-training. Uses Distiller's standard KnowledgeDistillationPolicy
# via train.py's built-in --kd-* flags (no custom training-loop modifications).
#
# Starting point      : best fine-tuned QAT checkpoint from previous run
# Student             : ai85tinierssdface (same architecture as before)
# Teacher             : retinaface_mbnet025 (wrapped in models/retinaface_teacher.py)
# Teacher weights     : pretrained/retinaface_mbnet025.pth (from biubug6/Pytorch_Retinaface)
# Dataset             : widerface_easy_medium  (same as plain fine-tune)
# QAT policy          : policies/qat_policy_facedet_finetune.yaml (same)
# Loss mix            : student loss (vs. GT) * 0.5 + KD distill loss * 0.5
# KD temperature      : 4 (standard SSD-KD soft-label temperature)
# Epochs              : 20  (KD typically needs more than plain fine-tune)
#
# Expected runtime on CPU:
#   Teacher forward at 640x640 adds ~1.5s per batch on top of student.
#   At batch_size=32 and ~12k batches per epoch -> ~5 hours per epoch.
#   20 epochs -> ~4 days nonstop. Use --epochs N to shorten for a smoke test.
#
# Usage (run from ai8x-training/):
#   sh scripts/finetune_widerface_kd.sh                    # full 20-epoch run
#   sh scripts/finetune_widerface_kd.sh --epochs 1         # smoke test
#   sh scripts/finetune_widerface_kd.sh --batch-size 16    # if RAM-constrained

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRAIN_DIR="$(dirname "$SCRIPT_DIR")"

# Use the best fine-tuned checkpoint from the plain (non-KD) WiderFace run as starting point.
STUDENT_INIT="${TRAIN_DIR}/logs/2026.05.27-035854/qat_best.pth.tar"
TEACHER_CKPT="${TRAIN_DIR}/pretrained/retinaface_mbnet025.pth"

if [ ! -f "${STUDENT_INIT}" ]; then
    echo "ERROR: student initialization checkpoint not found: ${STUDENT_INIT}"
    exit 1
fi
if [ ! -f "${TEACHER_CKPT}" ]; then
    echo "ERROR: teacher checkpoint not found: ${TEACHER_CKPT}"
    echo "Download mobilenet0.25_Final.pth from biubug6/Pytorch_Retinaface and place it there."
    exit 1
fi

echo "=== WiderFace KD fine-tune ==="
echo "  Student init : ${STUDENT_INIT}"
echo "  Teacher ckpt : ${TEACHER_CKPT}"
echo "  Dataset      : widerface_easy_medium"
echo "  LR           : 3e-5  (lower than plain fine-tune since teacher already steers)"
echo "  Loss mix     : 0.5 * student + 0.5 * distill"
echo "  Temperature  : 4"
echo "  Epochs       : 20  (override with --epochs N)"
echo ""

python "${TRAIN_DIR}/train.py" \
    --deterministic \
    --print-freq 50 \
    --epochs 5 \
    --optimizer Adam \
    --lr 3e-5 \
    --wd 5e-4 \
    --model ai85tinierssdface \
    --use-bias \
    --dataset widerface_easy_medium \
    --data "${TRAIN_DIR}/datasets" \
    --device MAX78000 \
    --obj-detection \
    --obj-detection-params "${TRAIN_DIR}/parameters/obj_detection_params_facedet.yaml" \
    --batch-size 32 \
    --qat-policy "${TRAIN_DIR}/policies/qat_policy_facedet_finetune.yaml" \
    --exp-load-weights-from "${STUDENT_INIT}" \
    --reset-optimizer \
    --validation-split 0.1 \
    --kd-teacher retinaface_mbnet025 \
    --kd-resume "${TEACHER_CKPT}" \
    --kd-student-wt 0.5 \
    --kd-distill-wt 0.5 \
    --kd-teacher-wt 0 \
    --kd-temperature 4 \
    --kd-start-epoch 0 \
    "$@"
