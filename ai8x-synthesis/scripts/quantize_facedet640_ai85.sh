#!/bin/sh
# Quantize the 640x480 GRAYSCALE face detector (ai85tinierssdface640) for MAX78000.
#
# INPUT : trained/facedet640-qat8.pth.tar  -- the qat_best.pth.tar from the Kaggle
#         QAT run (BN already fused, 217 tensors, fake-quant weights).
# OUTPUT: trained/facedet640-qat8-q.pth.tar -- hard INT8 checkpoint for ai8xize.
#
# Copy the downloaded qat_best.pth.tar to trained/facedet640-qat8.pth.tar first.
python quantize.py trained/facedet640-qat8.pth.tar trained/facedet640-qat8-q.pth.tar \
    --device MAX78000 -v "$@"
