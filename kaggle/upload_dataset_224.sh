#!/bin/sh
# upload_dataset_224.sh <kaggle-username>
# ---------------------------------------
# Create + upload the 224-direct WiderFace bundle as a NEW Kaggle dataset using
# the Kaggle CLI. Run AFTER you've placed your new account's API token at
# ~/.kaggle/kaggle.json (chmod 600).
#
#   sh kaggle_setup/upload_dataset_224.sh <your-new-kaggle-username>
#
# Result: a dataset at  <username>/widerface-on-max-224
# Then set DATASET_SLUG = "<username>/widerface-on-max-224" in
# kaggle_setup/kaggle_notebook_highres.py and run the notebook.

set -e

USER_NAME="$1"
SLUG="widerface-on-max-224"
STAGE="/tmp/kaggle_ds_224"
BUNDLE="/tmp/ai8x_kaggle_bundle_224.tar.gz"

if [ -z "${USER_NAME}" ]; then
    echo "Usage: sh kaggle_setup/upload_dataset_224.sh <your-new-kaggle-username>"
    exit 1
fi
if [ ! -f "${HOME}/.kaggle/kaggle.json" ]; then
    echo "ERROR: ${HOME}/.kaggle/kaggle.json not found."
    echo "  1. New Kaggle account -> Settings -> API -> 'Create New Token' (downloads kaggle.json)"
    echo "  2. mkdir -p ~/.kaggle && mv <downloaded>/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json"
    exit 1
fi

mkdir -p "${STAGE}"
# Make sure the bundle is in the staging folder (hardlink to avoid 319MB copy).
if [ ! -f "${STAGE}/$(basename ${BUNDLE})" ]; then
    ln -f "${BUNDLE}" "${STAGE}/" 2>/dev/null || cp "${BUNDLE}" "${STAGE}/"
fi

# Dataset metadata (slug + license). 'id' must be username/slug.
cat > "${STAGE}/dataset-metadata.json" <<EOF
{
  "title": "widerface-on-max-224",
  "id": "${USER_NAME}/${SLUG}",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

echo "== Uploading ${STAGE} as ${USER_NAME}/${SLUG} (319 MB, may take a few min) =="
kaggle datasets create -p "${STAGE}" --dir-mode tar

echo ""
echo "Done. Dataset: https://www.kaggle.com/datasets/${USER_NAME}/${SLUG}"
echo "Next:"
echo "  1. Set DATASET_SLUG = \"${USER_NAME}/${SLUG}\" in kaggle_setup/kaggle_notebook_highres.py"
echo "  2. New notebook -> attach this dataset -> GPU T4 x2, Internet ON -> paste notebook -> Run All"
