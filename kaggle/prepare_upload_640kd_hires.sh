#!/bin/sh
# prepare_upload_640kd_hires.sh
# -----------------------------
# Bundle for the HIGH-RES RGB-TEACHER KD run (kaggle_notebook_640gray_kd_hires.py).
#
# Contents are IDENTICAL to the plain 640gray bundle (repo code + native WIDER zips) --
# the only difference is a distinct, descriptive output name so it lives as its OWN
# Kaggle dataset, separate from the plain 640gray bundle. The notebook re-preps the
# data to 1024x768 RGB at runtime (the dual-view loader derives the 640 gray student +
# 1024 RGB teacher from it).
#
# This reuses prepare_upload_640gray.sh (which copies the edited code -- incl. the
# dual-view loader, the retinaface_resnet50_640rgbhi teacher, and the train.py stash --
# AND asserts that hi-res code is present), then renames the artifact.
#
#   sh kaggle_setup/prepare_upload_640kd_hires.sh
#
# Output: /tmp/ai8x_kaggle_bundle_640kd_hires_rgb.tar.gz
# Upload as a NEW Kaggle dataset, e.g. slug:  widerface-640kd-hires-rgb
# and set DATASET_SLUG in kaggle_notebook_640gray_kd_hires.py to match.

set -e

ROOT="/home/vdixit/vdixit_max78k"
SRC="/tmp/ai8x_kaggle_bundle_640gray.tar.gz"
DST="/tmp/ai8x_kaggle_bundle_640kd_hires_rgb.tar.gz"

# Build the shared bundle (code + native zips + hi-res code asserts).
sh "${ROOT}/kaggle_setup/prepare_upload_640gray.sh"

# Rename to the descriptive hi-res KD name (mv -> single artifact, no double disk).
mv "${SRC}" "${DST}"

echo ""
echo "================================================================"
echo "Hi-res RGB-teacher KD bundle ready:"
ls -lh "${DST}"
echo ""
echo "Upload as a NEW Kaggle dataset (suggested slug: widerface-640kd-hires-rgb),"
echo "then set DATASET_SLUG in kaggle_setup/kaggle_notebook_640gray_kd_hires.py."
echo "================================================================"
