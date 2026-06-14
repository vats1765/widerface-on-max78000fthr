#!/bin/bash
# run_widerface_benchmark.sh
# --------------------------
# Complete before-vs-after WiderFace fine-tuning benchmark.
#
# Steps
# -----
#  1. Evaluate the ADI pretrained checkpoint on WiderFace val (Easy/Medium/Hard).
#  2. Fine-tune for 15 epochs on WiderFace Easy+Medium training data.
#  3. Evaluate the best fine-tuned checkpoint.
#  4. Print a comparison table.
#
# Usage (run from ai8x-training/):
#   bash scripts/run_widerface_benchmark.sh [--epochs N] [--batch-size B]
#
# Options forwarded to finetune_widerface.sh (and then to train.py):
#   --epochs N         number of fine-tuning epochs (default: 15)
#   --batch-size B     mini-batch size (default: 64)
#
# Results are also saved to logs/widerface_benchmark_<timestamp>.txt

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRAIN_DIR="$(dirname "$SCRIPT_DIR")"
PRETRAINED="${TRAIN_DIR}/../ai8x-synthesis/trained/ai85-facedet-tinierssd-qat8.pth.tar"
EVAL_SCRIPT="${TRAIN_DIR}/eval_widerface_difficulty.py"

TS=$(date +"%Y.%m.%d-%H%M%S")
LOG_FILE="${TRAIN_DIR}/logs/widerface_benchmark_${TS}.txt"
mkdir -p "${TRAIN_DIR}/logs"

tee_log() { tee -a "${LOG_FILE}"; }

echo "" | tee_log
echo "============================================================" | tee_log
echo "  WiderFace Before-vs-After Benchmark  (${TS})" | tee_log
echo "============================================================" | tee_log

# ------------------------------------------------------------------ #
# STEP 1: Baseline evaluation (ADI pretrained, no WiderFace tuning)  #
# ------------------------------------------------------------------ #
echo "" | tee_log
echo "STEP 1 — Baseline evaluation on WiderFace val" | tee_log
echo "  checkpoint: ${PRETRAINED}" | tee_log
echo "" | tee_log

BASELINE_OUT=$( python "${EVAL_SCRIPT}" \
    --checkpoint "${PRETRAINED}" \
    --data "${TRAIN_DIR}/datasets" \
    --label "ADI_pretrained" 2>&1 )
echo "${BASELINE_OUT}" | tee_log

# Parse the RESULT: line written by eval_widerface_difficulty.py
BASELINE_LINE=$(echo "${BASELINE_OUT}" | grep '^RESULT:' | tail -1)
B_EASY=$(echo "${BASELINE_LINE}"   | cut -d: -f2 | cut -d, -f1)
B_MEDIUM=$(echo "${BASELINE_LINE}" | cut -d: -f2 | cut -d, -f2)
B_HARD=$(echo "${BASELINE_LINE}"   | cut -d: -f2 | cut -d, -f3)

# ------------------------------------------------------------------ #
# STEP 2: Fine-tuning                                                 #
# ------------------------------------------------------------------ #
echo "" | tee_log
echo "STEP 2 — Fine-tuning from ADI pretrained checkpoint" | tee_log
echo "" | tee_log

"${SCRIPT_DIR}/finetune_widerface.sh" "$@" 2>&1 | tee_log

# Find the best checkpoint from the most recent fine-tuning run
LATEST_LOG_DIR=$(ls -td "${TRAIN_DIR}/logs"/20*/ 2>/dev/null | head -1)
# prefer qat_best > best in the log dir
if [ -f "${LATEST_LOG_DIR}/qat_best.pth.tar" ]; then
    FINETUNED="${LATEST_LOG_DIR}/qat_best.pth.tar"
elif [ -f "${LATEST_LOG_DIR}/best.pth.tar" ]; then
    FINETUNED="${LATEST_LOG_DIR}/best.pth.tar"
else
    echo "ERROR: could not find fine-tuned checkpoint in ${LATEST_LOG_DIR}" | tee_log
    exit 1
fi

echo "" | tee_log
echo "Best fine-tuned checkpoint: ${FINETUNED}" | tee_log

# ------------------------------------------------------------------ #
# STEP 3: Post-fine-tune evaluation                                   #
# ------------------------------------------------------------------ #
echo "" | tee_log
echo "STEP 3 — Post-fine-tune evaluation on WiderFace val" | tee_log
echo "" | tee_log

FINETUNED_OUT=$( python "${EVAL_SCRIPT}" \
    --checkpoint "${FINETUNED}" \
    --data "${TRAIN_DIR}/datasets" \
    --label "finetuned" 2>&1 )
echo "${FINETUNED_OUT}" | tee_log

FINETUNED_LINE=$(echo "${FINETUNED_OUT}" | grep '^RESULT:' | tail -1)
F_EASY=$(echo "${FINETUNED_LINE}"   | cut -d: -f2 | cut -d, -f1)
F_MEDIUM=$(echo "${FINETUNED_LINE}" | cut -d: -f2 | cut -d, -f2)
F_HARD=$(echo "${FINETUNED_LINE}"   | cut -d: -f2 | cut -d, -f3)

# ------------------------------------------------------------------ #
# STEP 4: Comparison table                                            #
# ------------------------------------------------------------------ #
python - <<PYEOF 2>&1 | tee_log
b_easy   = float("${B_EASY}")
b_medium = float("${B_MEDIUM}")
b_hard   = float("${B_HARD}")
f_easy   = float("${F_EASY}")
f_medium = float("${F_MEDIUM}")
f_hard   = float("${F_HARD}")

sep = "=" * 60
print()
print(sep)
print("  WiderFace mAP@0.5 — Before vs After Fine-Tuning")
print(sep)
print(f"  {'Level':<12}  {'Before':>8}  {'After':>8}  {'Delta':>8}")
print("-" * 60)
print(f"  {'Easy':12}  {b_easy*100:7.2f}%  {f_easy*100:7.2f}%  {(f_easy-b_easy)*100:+7.2f}%")
print(f"  {'Medium':12}  {b_medium*100:7.2f}%  {f_medium*100:7.2f}%  {(f_medium-b_medium)*100:+7.2f}%")
print(f"  {'Hard':12}  {b_hard*100:7.2f}%  {f_hard*100:7.2f}%  {(f_hard-b_hard)*100:+7.2f}%")
print(sep)
PYEOF

echo "" | tee_log
echo "Full log saved to: ${LOG_FILE}" | tee_log
