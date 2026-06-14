#!/bin/sh
# prepare_upload_eresfd.sh
# ------------------------
# Bundle for the LANDSCAPE EResFD-lite32 run (ai85eresfdlite32, 224x160 W=224 H=160).
# Stages a LANDSCAPE 224x160 RGB WiderFace set (prepped DIRECTLY from native, single
# resize -> no portrait->landscape double-stretch) as datasets/widerface, plus the
# code (the eresfd model, the widerface_aug_eresfd loader, and the landscape-aware
# eval_widerface_difficulty.py).
#
# Run the landscape prep FIRST (RGB, 224 wide x 160 tall, single resize from native):
#   cd ai8x-training
#   WIDER_IMG_W=224 WIDER_IMG_H=160 WIDER_OUT=datasets/widerface_eresfd_land \
#     WIDER_NATIVE_ROOT=/mnt/c/Users/Vatsal/WIDER_FACE python3 prepare_wider_direct.py
#
# Then:  sh kaggle_setup/prepare_upload_eresfd.sh   -> /tmp/ai8x_kaggle_bundle_eresfd.tar.gz
# Upload as a Kaggle dataset (e.g. slug widerface-eresfd-land), set DATASET_SLUG in
# kaggle_notebook_eresfd32.py.

set -e

ROOT="/home/vdixit/vdixit_max78k"
TRAIN_DIR="${ROOT}/ai8x-training"
SRC_DATA="${TRAIN_DIR}/datasets/widerface_eresfd_land"   # landscape 224x160 RGB
STAGE="/tmp/ai8x_kaggle_stage_eresfd"
OUT="/tmp/ai8x_kaggle_bundle_eresfd.tar.gz"

if [ ! -d "${SRC_DATA}/train/images" ] || [ ! -d "${SRC_DATA}/val/images" ]; then
    echo "ERROR: ${SRC_DATA} not found. Run the landscape prep first:"
    echo "  cd ${TRAIN_DIR} && WIDER_IMG_W=224 WIDER_IMG_H=160 \\"
    echo "    WIDER_OUT=datasets/widerface_eresfd_land python3 prepare_wider_direct.py"
    exit 1
fi

rm -rf "${STAGE}"
mkdir -p "${STAGE}/ai8x-training"

echo "== Copying code (incl eval_widerface_difficulty.py for the bundled eval) =="
for f in train.py eval_widerface_difficulty.py prepare_wider_direct.py \
         ai8x.py ai8x_blocks.py ai8x_fpn.py ai8x_ofa.py ai8x_nas.py \
         parsecmd.py parse_qat_yaml.py nnplot.py sample.py devices.py \
         nas_auto_generator.py yamlwriter.py \
         requirements.txt requirements-base.txt requirements-datasets.txt \
         requirements-distiller.txt; do
    [ -f "${TRAIN_DIR}/${f}" ] && cp "${TRAIN_DIR}/${f}" "${STAGE}/ai8x-training/"
done

for d in models datasets policies parameters utils scripts losses nas; do
    [ -d "${TRAIN_DIR}/${d}" ] && cp -r "${TRAIN_DIR}/${d}" "${STAGE}/ai8x-training/"
done

# Sanity: the eresfd model + the landscape loader + the eval must be in the bundle.
[ -f "${STAGE}/ai8x-training/models/ai85net-eresfd-lite32.py" ] || { echo "ERROR: eresfd model missing"; exit 1; }
[ -f "${STAGE}/ai8x-training/eval_widerface_difficulty.py" ] || { echo "ERROR: eval script missing"; exit 1; }
grep -q "widerface_aug_eresfd" "${STAGE}/ai8x-training/datasets/widerface.py" || { echo "ERROR: landscape loader missing"; exit 1; }

# Drop the bundled DATA dirs (keep only loader .py); stage the landscape set below.
rm -rf "${STAGE}/ai8x-training/datasets/widerface" \
       "${STAGE}/ai8x-training/datasets/widerface_224" \
       "${STAGE}/ai8x-training/datasets/widerface_640gray" \
       "${STAGE}/ai8x-training/datasets/widerface_eresfd_land"

# Distiller (strip the heavy bits)
mkdir -p "${STAGE}/ai8x-training/distiller"
cp -r "${TRAIN_DIR}/distiller/distiller" "${STAGE}/ai8x-training/distiller/"
cp "${TRAIN_DIR}/distiller/setup.py" "${STAGE}/ai8x-training/distiller/" 2>/dev/null || true
cp "${TRAIN_DIR}/distiller/requirements.txt" "${STAGE}/ai8x-training/distiller/" 2>/dev/null || true

# --- Stage the LANDSCAPE 224x160 RGB data AS datasets/widerface ---
echo "== Staging landscape 224x160 RGB data as datasets/widerface =="
mkdir -p "${STAGE}/ai8x-training/datasets/widerface"
echo "  train images..."; cp -r "${SRC_DATA}/train" "${STAGE}/ai8x-training/datasets/widerface/"
echo "  val images...";   cp -r "${SRC_DATA}/val"   "${STAGE}/ai8x-training/datasets/widerface/"

find "${STAGE}" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
find "${STAGE}" -name '*.pyc' -delete 2>/dev/null || true

echo ""
echo "== Verifying a sample image is 224x160 (W x H) RGB =="
python3 - "$STAGE" <<'PY'
import sys, glob
from PIL import Image
g = sorted(glob.glob(sys.argv[1] + "/ai8x-training/datasets/widerface/val/images/*.jpg"))
if g:
    im = Image.open(g[0])
    print("val images:", len(g), "| sample size:", im.size, "| mode:", im.mode,
          "(expect (224, 160) and RGB)")
else:
    print("val images: NONE")
PY

echo ""
echo "== Creating tarball =="
cd "${STAGE}"
tar -czf "${OUT}" ai8x-training
ls -lh "${OUT}"
echo ""
echo "Bundle ready: ${OUT}"
echo "Upload as a NEW Kaggle Dataset (slug e.g. widerface-eresfd-land), then set"
echo "DATASET_SLUG in kaggle_setup/kaggle_notebook_eresfd32.py."
