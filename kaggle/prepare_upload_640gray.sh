#!/bin/sh
# prepare_upload_640gray.sh
# -------------------------
# Bundle CODE + NATIVE WIDER_FACE zips for the ai85tinierssdface640 detector.
# The 640x480 grayscale prep is NOT done here -- it runs INSIDE the notebook
# (kaggle_notebook_640gray.py finds the native zips, unzips, and resizes to
# 640x480 grayscale via the bundled prepare_wider_direct.py). So this is a
# one-time upload of source data; no local prep needed.
#
# Output: /tmp/ai8x_kaggle_bundle_640gray.tar.gz  (~1.8 GB: mostly the native zips)
# Upload as a NEW Kaggle dataset (e.g. slug widerface-on-max-640gray) and point
# kaggle_notebook_640gray.py's DATASET_SLUG at it.
#
#   sh kaggle_setup/prepare_upload_640gray.sh
#
# ALTERNATIVE: if you already have a native WIDER_FACE Kaggle dataset (or use a
# public one), you DON'T need this bundle's data -- attach that dataset too and
# the notebook will discover WIDER_train/WIDER_val/wider_face_split under
# /kaggle/input. In that case a code-only bundle suffices.

set -e

ROOT="/home/vdixit/vdixit_max78k"
TRAIN_DIR="${ROOT}/ai8x-training"
NATIVE="${WIDER_NATIVE_ROOT:-/mnt/c/Users/Vatsal/WIDER_FACE}"
STAGE="/tmp/ai8x_kaggle_stage_640gray"
OUT="/tmp/ai8x_kaggle_bundle_640gray.tar.gz"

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

# Sanity: the new 640 model file + prep script MUST be in the bundle.
[ -f "${STAGE}/ai8x-training/models/ai85net-tinierssd-face-640gray.py" ] || { echo "ERROR: 640 model missing"; exit 1; }
[ -f "${STAGE}/ai8x-training/prepare_wider_direct.py" ] || { echo "ERROR: prepare_wider_direct.py missing"; exit 1; }
# Sanity: hi-res RGB-teacher KD code (used by kaggle_notebook_640gray_kd_hires.py).
# Catches a STALE bundle built before the dual-view + hi-res-teacher edits landed.
grep -q "widerface_dualkd_640gray" "${STAGE}/ai8x-training/datasets/widerface.py" || { echo "ERROR: dual-view KD loader (widerface_dualkd_640gray) missing -- stale widerface.py"; exit 1; }
grep -q "retinaface_resnet50_640rgbhi" "${STAGE}/ai8x-training/models/retinaface_teacher.py" || { echo "ERROR: hi-res teacher factory (retinaface_resnet50_640rgbhi) missing -- stale retinaface_teacher.py"; exit 1; }
grep -q "kd_teacher_input" "${STAGE}/ai8x-training/train.py" || { echo "ERROR: dual-view stash (kd_teacher_input) missing -- stale train.py"; exit 1; }

# The cp -r datasets above drags in actual DATA dirs; wipe them (notebook preps fresh).
rm -rf "${STAGE}/ai8x-training/datasets/widerface" \
       "${STAGE}/ai8x-training/datasets/widerface_224" \
       "${STAGE}/ai8x-training/datasets/widerface_640gray"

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
echo "Upload as a NEW Kaggle Dataset (slug e.g. widerface-on-max-640gray), then set"
echo "DATASET_SLUG in kaggle_setup/kaggle_notebook_640gray.py. The notebook runs the"
echo "640x480 grayscale prep itself -- no local prep step needed."
