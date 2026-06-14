#!/bin/sh
# prepare_upload.sh
# -----------------
# Bundle the minimum set of files needed to train ai85tinierssdfacev2
# (Option D) on Kaggle. Output: /tmp/ai8x_kaggle_bundle.tar.gz
#
# Run from project root:
#   sh kaggle_setup/prepare_upload.sh

set -e

ROOT="/home/vdixit/vdixit_max78k"
TRAIN_DIR="${ROOT}/ai8x-training"
STAGE="/tmp/ai8x_kaggle_stage"
OUT="/tmp/ai8x_kaggle_bundle_eresfd.tar.gz"

rm -rf "${STAGE}"
mkdir -p "${STAGE}/ai8x-training"

echo "== Copying code (excluding heavy non-essentials) =="

# Top-level files needed by train.py
# (train.py imports: ai8x, ai8x_nas, datasets, nnplot, parse_qat_yaml, sample,
#                    parsecmd, devices, plus models/losses/nas/utils packages)
for f in train.py ai8x.py ai8x_blocks.py ai8x_fpn.py ai8x_ofa.py \
         ai8x_nas.py parsecmd.py parse_qat_yaml.py nnplot.py sample.py \
         devices.py nas_auto_generator.py yamlwriter.py \
         eval_widerface_difficulty.py \
         requirements.txt requirements-base.txt requirements-datasets.txt \
         requirements-distiller.txt; do
    if [ -f "${TRAIN_DIR}/${f}" ]; then
        cp "${TRAIN_DIR}/${f}" "${STAGE}/ai8x-training/"
    fi
done

# Whole directories needed (losses/ has MultiBoxLoss, nas/ has parse_nas_yaml)
for d in models datasets policies parameters utils scripts losses nas; do
    if [ -d "${TRAIN_DIR}/${d}" ]; then
        cp -r "${TRAIN_DIR}/${d}" "${STAGE}/ai8x-training/"
    fi
done

# Distiller (strip the heavy bits)
mkdir -p "${STAGE}/ai8x-training/distiller"
cp -r "${TRAIN_DIR}/distiller/distiller" "${STAGE}/ai8x-training/distiller/"
cp "${TRAIN_DIR}/distiller/setup.py" "${STAGE}/ai8x-training/distiller/" 2>/dev/null || true
cp "${TRAIN_DIR}/distiller/requirements.txt" "${STAGE}/ai8x-training/distiller/" 2>/dev/null || true

# Warmstart checkpoint
mkdir -p "${STAGE}/ai8x-training/pretrained"
cp "${TRAIN_DIR}/pretrained/ai85tinierssdfacev2_warmstart.pth.tar" \
    "${STAGE}/ai8x-training/pretrained/"

# WiderFace data -- under datasets/widerface/{train,val}/{images,labels}
# (Note: cp -r above already copied datasets/widerface.py loader code.
#  Here we add the actual data files.)
mkdir -p "${STAGE}/ai8x-training/datasets/widerface"
echo "  WiderFace train images (138 MB)..."
cp -r "${TRAIN_DIR}/datasets/widerface/train" \
    "${STAGE}/ai8x-training/datasets/widerface/"
echo "  WiderFace val images (35 MB)..."
cp -r "${TRAIN_DIR}/datasets/widerface/val" \
    "${STAGE}/ai8x-training/datasets/widerface/"

# Remove things that bloat the bundle but aren't needed
find "${STAGE}" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
find "${STAGE}" -name '*.pyc' -delete 2>/dev/null || true
find "${STAGE}" -name '.pytest_cache' -type d -exec rm -rf {} + 2>/dev/null || true
find "${STAGE}/ai8x-training/datasets" -maxdepth 1 -name '*' -type d \
    ! -name 'widerface' ! -name 'datasets' -exec rm -rf {} + 2>/dev/null || true

# Sanity
echo ""
echo "== Stage contents (top level) =="
ls -la "${STAGE}/ai8x-training/" | head -30
echo ""
echo "== Sizes =="
du -sh "${STAGE}/ai8x-training/datasets/widerface" "${STAGE}/ai8x-training/distiller" \
    "${STAGE}/ai8x-training/models" "${STAGE}/ai8x-training/pretrained" \
    "${STAGE}/ai8x-training"

# Create tarball
echo ""
echo "== Creating tarball =="
cd "${STAGE}"
tar -czf "${OUT}" ai8x-training
ls -lh "${OUT}"

echo ""
echo "Bundle ready at: ${OUT}"
echo "Upload this as a Kaggle Dataset, then proceed per kaggle_setup/README.md"
