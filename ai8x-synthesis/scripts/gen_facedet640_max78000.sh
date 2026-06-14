#!/bin/sh
# Generate the MAX78000 C deployment project for the 640x480 GRAYSCALE face
# detector (ai85tinierssdface640) from the quantized QAT checkpoint.
#
# Prereqs (run from ai8x-synthesis/ with its venv active):
#   1. trained/facedet640-qat8-q.pth.tar  -- produced by quantize_facedet640_ai85.sh
#   2. tests/sample_widerface640gray.npy  -- a (1,480,640) sample input, produced by
#      the official --generate-sample path in ai8x-training (see facedet640_deploy.md).
#
# The arch already PASSED a fit-check on networks/facedet640.yaml (EXIT 0, weights
# 44.7%, data-mem fits 32KiB/inst). Needs --fifo (streaming stem) + --overlap-data.
# Anchors are decoded in host software (detect_objects), so they do NOT enter the C
# graph -- this YAML is anchor-independent.
DEVICE="MAX78000"
TARGET="sdk/Examples/$DEVICE/CNN"
COMMON_ARGS="--device $DEVICE --timer 0 --display-checkpoint --verbose"

python ai8xize.py --test-dir $TARGET --prefix facedet640 \
    --checkpoint-file trained/facedet640-qat8-q.pth.tar \
    --config-file networks/facedet640.yaml \
    --sample-input tests/sample_widerface640gray.npy \
    --fifo --overlap-data $COMMON_ARGS "$@"
