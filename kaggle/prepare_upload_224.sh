#!/bin/sh
# prepare_upload_224.sh
# ---------------------
# Like prepare_upload.sh, but bundles the DIRECT-PREP 224x168 dataset
# (datasets/widerface_224, produced by prepare_wider_direct.py) instead of the
# lossy 128x128 set. The data is staged under the bundle as `datasets/widerface`
# so NOTHING on the Kaggle side changes: train.py still uses --dataset widerface
# and the model input stays (3, 224, 168). Only the image fidelity differs.
#
# Output: /tmp/ai8x_kaggle_bundle_kd.tar.gz   (override with OUT=... env var)
# This bundle is KD-capable (includes models/retinaface/ + the adapted
# retinaface_teacher.py + utils/kd_objectdetection.py + the mobile0.25 teacher
# weights) AND still serves the plain-H notebook (identical training tree/data).
# Upload as a Kaggle dataset (e.g. slug widerface-on-max-kd) and point the KD
# notebook's DATASET_SLUG at it.
#
#   sh kaggle_setup/prepare_upload_224.sh

set -e

ROOT="/home/vdixit/vdixit_max78k"
TRAIN_DIR="${ROOT}/ai8x-training"
SRC_DATA="${TRAIN_DIR}/datasets/widerface_224"     # <-- the direct-prep output
STAGE="/tmp/ai8x_kaggle_stage_224"
OUT="${OUT:-/tmp/ai8x_kaggle_bundle_kd.tar.gz}"

if [ ! -d "${SRC_DATA}/train/images" ] || [ ! -d "${SRC_DATA}/val/images" ]; then
    echo "ERROR: ${SRC_DATA} not found or incomplete."
    echo "Run first:  cd ${TRAIN_DIR} && python3 prepare_wider_direct.py"
    exit 1
fi

rm -rf "${STAGE}"
mkdir -p "${STAGE}/ai8x-training"

echo "== Copying code (excluding heavy non-essentials) =="
for f in train.py ai8x.py ai8x_blocks.py ai8x_fpn.py ai8x_ofa.py \
         ai8x_nas.py parsecmd.py parse_qat_yaml.py nnplot.py sample.py \
         devices.py nas_auto_generator.py yamlwriter.py \
         requirements.txt requirements-base.txt requirements-datasets.txt \
         requirements-distiller.txt; do
    [ -f "${TRAIN_DIR}/${f}" ] && cp "${TRAIN_DIR}/${f}" "${STAGE}/ai8x-training/"
done

for d in models datasets policies parameters utils scripts losses nas; do
    [ -d "${TRAIN_DIR}/${d}" ] && cp -r "${TRAIN_DIR}/${d}" "${STAGE}/ai8x-training/"
done

# The cp -r datasets above also drags in the actual DATA dirs (the old 128px
# widerface AND widerface_224). Wipe both from the stage so we can place the
# 224 data cleanly below -- we only want the loader .py files from datasets/.
rm -rf "${STAGE}/ai8x-training/datasets/widerface" \
       "${STAGE}/ai8x-training/datasets/widerface_224"

# Distiller (strip the heavy bits)
mkdir -p "${STAGE}/ai8x-training/distiller"
cp -r "${TRAIN_DIR}/distiller/distiller" "${STAGE}/ai8x-training/distiller/"
cp "${TRAIN_DIR}/distiller/setup.py" "${STAGE}/ai8x-training/distiller/" 2>/dev/null || true
cp "${TRAIN_DIR}/distiller/requirements.txt" "${STAGE}/ai8x-training/distiller/" 2>/dev/null || true

# Warmstart checkpoint (v2 epoch-0 seed; the real v2 FP32 best is a separate dataset)
mkdir -p "${STAGE}/ai8x-training/pretrained"
cp "${TRAIN_DIR}/pretrained/ai85tinierssdfacev2_warmstart.pth.tar" \
    "${STAGE}/ai8x-training/pretrained/" 2>/dev/null || true

# RetinaFace mobile0.25 teacher weights (~1.7MB) so the KD notebook's mobile0.25
# fallback is zero-setup. The strong resnet50 teacher weights (~110MB) are a
# separate attach -- too big to bundle. (Used by kaggle_notebook_highres_H_KD.py.)
cp "${TRAIN_DIR}/pretrained/retinaface_mbnet025.pth" \
    "${STAGE}/ai8x-training/pretrained/" 2>/dev/null || true

# --- The ONLY real difference vs prepare_upload.sh: stage widerface_224 AS widerface ---
echo "== Staging direct-prep 224x168 data as datasets/widerface =="
mkdir -p "${STAGE}/ai8x-training/datasets/widerface"
echo "  train images..."
cp -r "${SRC_DATA}/train" "${STAGE}/ai8x-training/datasets/widerface/"
echo "  val images..."
cp -r "${SRC_DATA}/val"   "${STAGE}/ai8x-training/datasets/widerface/"

# Drop the bundled copy of widerface_224 itself (we only want it once, as widerface)
rm -rf "${STAGE}/ai8x-training/datasets/widerface_224" 2>/dev/null || true

# Remove bloat
find "${STAGE}" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
find "${STAGE}" -name '*.pyc' -delete 2>/dev/null || true
find "${STAGE}" -name '.pytest_cache' -type d -exec rm -rf {} + 2>/dev/null || true
find "${STAGE}/ai8x-training/datasets" -maxdepth 1 -type d \
    ! -name 'widerface' ! -name 'datasets' -exec rm -rf {} + 2>/dev/null || true

echo ""
echo "== Sizes =="
du -sh "${STAGE}/ai8x-training/datasets/widerface" "${STAGE}/ai8x-training"

echo ""
echo "== Verifying a sample image is 168x224 (optional; needs Pillow) =="
# Non-fatal sanity print: a missing PIL must NOT abort the build (set -e).
python3 - "$STAGE" <<'PY' || echo "  (skipped image check -- Pillow not installed)"
import sys, glob
try:
    from PIL import Image
except ImportError:
    print("  (skipped: PIL/Pillow not available)"); sys.exit(0)
g = sorted(glob.glob(sys.argv[1] + "/ai8x-training/datasets/widerface/val/images/*.jpg"))
print("val images:", len(g), "| sample size:", Image.open(g[0]).size if g else "NONE")
PY

echo ""
echo "== Creating tarball =="
cd "${STAGE}"
tar -czf "${OUT}" ai8x-training
ls -lh "${OUT}"
echo ""
echo "Bundle ready: ${OUT}"
echo "Upload as a NEW Kaggle Dataset, then set DATASET_SLUG in"
echo "kaggle_setup/kaggle_notebook_highres.py to that slug."
