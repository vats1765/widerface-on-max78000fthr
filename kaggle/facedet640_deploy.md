# facedet640 (640×480 grayscale) — QAT → MAX78000 deployment

Deployable model = `ai85tinierssdface640`, **OLD anchors (1.0, 0.75)** (the
new-anchor re-tune was tried and reverted — didn't help mAP). All artifacts below
must use the OLD-anchor model file; do NOT rebuild the Kaggle bundle from a model
file carrying (0.75, 0.48).

## 1. QAT on Kaggle  →  `qat_best.pth.tar`

Notebook: `kaggle_setup/kaggle_notebook_640gray_qat.py`

Attach to the notebook:
- the **existing 640gray bundle** (old anchors — the same one used for the FP32
  runs; carries the native WIDER_FACE zips so it preps data on-Kaggle). **Do not
  rebuild it.**
- the **new FP32-cont checkpoint** `best.pth.tar` (Easy 68.51 / Med 40.03 /
  Hard 25.30). Attach ONLY this checkpoint so the warm-start picks it (the loader
  greps `best.*` first; two `best.pth.tar` datasets would be ambiguous).

What it does: restamps the FP32 ckpt to epoch 0 → clean lean-load → 18 epochs
(ep0 FP32 warmup + ep1–17 QAT 8-bit via `qat_policy_facedet.yaml`), lr 5e-4 /1.4
every 4 ep → saves **`qat_best.pth.tar`** (BN-fused, 217 tensors) → authoritative
eval WITHOUT `--no-qat` (the real INT8 number). Expect ~1–3 pt drop vs FP32.

Download `qat_best.pth.tar`.

## 2. Quantize (local, ai8x-synthesis venv)

```sh
cd ai8x-synthesis
cp /path/to/qat_best.pth.tar trained/facedet640-qat8.pth.tar
./venv/bin/python - <<'EOF'  # or: source venv/bin/activate
EOF
./venv/bin/sh scripts/quantize_facedet640_ai85.sh   # -> trained/facedet640-qat8-q.pth.tar
```

(qat_best already has BN fused, so quantize.py just hardens fake-quant → INT8.)

## 3. Sample input  →  `tests/sample_widerface640gray.npy`

ai8xize needs a correctly-formatted (1,480,640) int8 sample. Produce it with the
official path in **ai8x-training** (needs the 640gray val set + the q-checkpoint):

```sh
cd ai8x-training
python train.py --evaluate --model ai85tinierssdface640 --use-bias \
  --dataset widerface_640gray --data datasets --device MAX78000 \
  --obj-detection --obj-detection-params \
    parameters/obj_detection_params_facedet_rebaseline.yaml \
  --exp-load-weights-from <qat_best.pth.tar> --qat-policy policies/qat_policy_facedet.yaml \
  --act-mode-8bit --generate-sample ../ai8x-synthesis/tests/sample_widerface640gray.npy \
  --batch-size 1 --gpus -1
```

(If local `datasets/widerface_640gray/val/images` is empty, regenerate it:
`WIDER_IMG_W=640 WIDER_IMG_H=480 WIDER_GRAY=1 WIDER_OUT=datasets/widerface_640gray
WIDER_NATIVE_ROOT=/mnt/c/Users/Vatsal/WIDER_FACE python prepare_wider_direct.py`.)

## 4. Synthesize the C project (local, ai8x-synthesis venv)

```sh
cd ai8x-synthesis
./venv/bin/sh scripts/gen_facedet640_max78000.sh
# -> sdk/Examples/MAX78000/CNN/facedet640/ (cnn.c, weights.h, main.c, ...)
```

Arch already passed a fit-check on `networks/facedet640.yaml` (EXIT 0; weights
44.7%, data-mem fits 32 KiB/inst, ~4.4M cycles ≈ 44 ms @100 MHz). Needs
`--fifo --overlap-data` (both baked into the gen script). The 4 detection heads
emit raw loc/cls; anchor decode + NMS run in host C (`detect_objects` port).
