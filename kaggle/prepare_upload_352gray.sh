#!/bin/sh
# prepare_upload_352gray.sh
# -------------------------
# Bundle CODE (incl. the NEW 352 model + 352 loaders + 352 QAT policy) + NATIVE
# WIDER_FACE zips for the ai85tinierssdface352 detector (352x256 grayscale, the
# camera-COHERENT deploy resolution on the MAX78000FTHR).
#
# Self-contained ON PURPOSE: the notebook's _find_path() grabs the FIRST
# ai8x-training/ it sees under /kaggle/input, so we must NOT rely on the old
# 640gray dataset (it carries STALE code without the 352 model). This one bundle
# is the only code-bearing dataset you attach.
#
# The 352x256 grayscale prep runs INSIDE the notebook (kaggle_notebook_352gray.py
# re-preps the native zips to 352x256 -> native->352 in one bilinear resize, which
# also matches the deploy camera's 640->352 downscale).
#
# Output: /tmp/ai8x_kaggle_bundle_352gray.tar.gz  (~1.8 GB: mostly the native zips)
# Upload as a NEW Kaggle dataset (slug e.g. widerface-on-max-352gray) and point
# kaggle_notebook_352gray.py's DATASET_SLUG at it.
#
#   sh kaggle_setup/prepare_upload_352gray.sh
#   WIDER_NATIVE_ROOT=/path/to/WIDER_FACE sh kaggle_setup/prepare_upload_352gray.sh
#
# CODE-ONLY fast path (skip the 1.8 GB data) is NOT recommended here because of the
# stale-code pickup risk above; keep it self-contained.

set -e

ROOT="/home/vdixit/vdixit_max78k"
TRAIN_DIR="${ROOT}/ai8x-training"
NATIVE="${WIDER_NATIVE_ROOT:-/mnt/c/Users/Vatsal/WIDER_FACE}"
STAGE="/tmp/ai8x_kaggle_stage_352gray"
OUT="/tmp/ai8x_kaggle_bundle_352gray.tar.gz"

for z in WIDER_train.zip WIDER_val.zip wider_face_split.zip; do
    if [ ! -f "${NATIVE}/${z}" ]; then
        echo "ERROR: ${NATIVE}/${z} not found (set WIDER_NATIVE_ROOT)."
        exit 1
    fi
done

rm -rf "${STAGE}"
mkdir -p "${STAGE}/ai8x-training"

echo "== Copying code (excluding heavy non-essentials) =="
for f in train.py prepare_wider_direct.py ai8x.py ai8x_blocks.py ai8x_fpn.py \
         ai8x_ofa.py ai8x_nas.py parsecmd.py parse_qat_yaml.py nnplot.py sample.py \
         devices.py nas_auto_generator.py yamlwriter.py \
         requirements.txt requirements-base.txt requirements-datasets.txt \
         requirements-distiller.txt; do
    [ -f "${TRAIN_DIR}/${f}" ] && cp "${TRAIN_DIR}/${f}" "${STAGE}/ai8x-training/"
done

for d in models datasets policies parameters utils scripts losses nas; do
    [ -d "${TRAIN_DIR}/${d}" ] && cp -r "${TRAIN_DIR}/${d}" "${STAGE}/ai8x-training/"
done

# --- Sanity: the NEW 352 artifacts MUST be in the bundle (catches a stale tree) ---
[ -f "${STAGE}/ai8x-training/models/ai85net-tinierssd-face-352.py" ] || { echo "ERROR: 352 model missing"; exit 1; }
[ -f "${STAGE}/ai8x-training/policies/qat_policy_facedet_352.yaml" ] || { echo "ERROR: 352 QAT policy missing"; exit 1; }
[ -f "${STAGE}/ai8x-training/prepare_wider_direct.py" ] || { echo "ERROR: prepare_wider_direct.py missing"; exit 1; }
grep -q "def widerface_aug_352gray" "${STAGE}/ai8x-training/datasets/widerface.py" || { echo "ERROR: widerface_aug_352gray loader missing -- stale widerface.py"; exit 1; }
grep -q "class WiderFaceSSD352Gray" "${STAGE}/ai8x-training/datasets/widerface.py" || { echo "ERROR: WiderFaceSSD352Gray missing -- stale widerface.py"; exit 1; }
grep -q "ai85tinierssdface352" "${STAGE}/ai8x-training/models/ai85net-tinierssd-face-352.py" || { echo "ERROR: 352 factory missing"; exit 1; }

# The cp -r datasets above drags in actual DATA dirs; wipe them (notebook preps fresh).
rm -rf "${STAGE}/ai8x-training/datasets/widerface" \
       "${STAGE}/ai8x-training/datasets/widerface_224" \
       "${STAGE}/ai8x-training/datasets/widerface_640gray" \
       "${STAGE}/ai8x-training/datasets/widerface_352gray"

# Distiller (strip the heavy bits)
mkdir -p "${STAGE}/ai8x-training/distiller"
cp -r "${TRAIN_DIR}/distiller/distiller" "${STAGE}/ai8x-training/distiller/"
cp "${TRAIN_DIR}/distiller/setup.py" "${STAGE}/ai8x-training/distiller/" 2>/dev/null || true
cp "${TRAIN_DIR}/distiller/requirements.txt" "${STAGE}/ai8x-training/distiller/" 2>/dev/null || true

# --- Native WIDER_FACE source zips (the notebook unzips + preps these on Kaggle) ---
echo "== Staging native WIDER_FACE zips (train + val + split; NOT test) =="
mkdir -p "${STAGE}/ai8x-training/wider_native_src"
for z in WIDER_train.zip WIDER_val.zip wider_face_split.zip; do
    echo "  copying ${z} ($(du -h "${NATIVE}/${z}" | cut -f1)) ..."
    cp "${NATIVE}/${z}" "${STAGE}/ai8x-training/wider_native_src/"
done

# Remove bloat
find "${STAGE}" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
find "${STAGE}" -name '*.pyc' -delete 2>/dev/null || true

echo ""
echo "== Size =="
du -sh "${STAGE}/ai8x-training"

echo ""
echo "== Creating tarball (gzip -1 -- native zips are already compressed) =="
cd "${STAGE}"
tar -I 'gzip -1' -cf "${OUT}" ai8x-training
ls -lh "${OUT}"
echo ""
echo "Bundle ready: ${OUT}"
echo "Upload as a NEW Kaggle Dataset (slug e.g. widerface-on-max-352gray), then set"
echo "DATASET_SLUG in kaggle_setup/kaggle_notebook_352gray.py. The notebook re-preps"
echo "the data to 352x256 grayscale itself -- no local prep step needed."
