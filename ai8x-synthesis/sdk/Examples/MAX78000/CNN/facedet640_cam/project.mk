# facedet640_cam build config -- MAX78000FTHR, OV7692 camera, 640x480 grayscale.

BOARD = FTHR_RevA
CAMERA = OV7692

# CameraIF provides shared camera helpers/utilities used by the streaming path.
VPATH += .
VPATH += $(MAXIM_PATH)/Examples/MAX78000/CameraIF
IPATH += .
IPATH += $(MAXIM_PATH)/Examples/MAX78000/CameraIF

# Our SSD post-processing (anchor decode + NMS for the 12,740-prior 640gray heads).
SRCS += post_process.c

# 352x256 TARGET CONFIRMED COHERENT (2026-06-07): -DCAP_W=352 -DCAP_H=256 -DDRAIN_ONLY
# gave buffer=704, g_dma=256 lines, overflow=0, row-corr 0.66, visible stable image (no
# tearing) across 3 frames. This is the validated deploy resolution for a retrained model.
#
# Off-1:1 capture-width experiment (2026-06-07): swept CAP_W 320..640 in DRAIN_ONLY
# and measured thumbnail adjacent-row correlation. Coherence returns ONLY at <=352
# (1.8x+ downscale); 400-640 all tear. So a mild off-1:1 (e.g. 624) does NOT dodge the
# jitter -- the FTHR's coherent ceiling is ~352. Re-enable the test with:
#   PROJ_CFLAGS += -DCAP_W=<w>   and   PROJ_CFLAGS += -DDRAIN_ONLY   (touch main.c to rebuild).

# NOTE: do NOT set MFLOAT_ABI=softfp. The MAX78000 has an FPU and the SDK libraries
# are hard-float; forcing softfp mismatches the ABI/clock-math in the SDK init path
# -> camera_init's XCLK setup misbehaves and the OV7692 SCCB reset() poll hangs
# forever (and startup leaves .data uninitialized). expf/sqrtf work fine hard-float.
























