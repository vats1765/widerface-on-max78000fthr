# 352×256 Grayscale Face Detector — Kaggle Run (camera-coherent FTHR deploy)

New detector **`ai85tinierssdface352`**: the 640 network at **352×256 grayscale**, the
resolution the MAX78000FTHR + OV7692 can actually capture **coherently** (640-wide
capture shears; ≤352-wide is clean — verified on hardware: drain-only row-corr 0.66,
stable image, 256/256 lines, 0 overflow). Architecture is byte-identical to the 640
model, so the 640 FP32-CONT checkpoint (Easy 68.5) **warm-starts 100%** (302/302
tensors, 0 mismatches — verified locally). One run does FP32 resolution-adaptation
then QAT(INT8).

## What's new (already created in the repo)
| Artifact | Path |
|---|---|
| Model | `ai8x-training/models/ai85net-tinierssd-face-352.py` (fmap 32×44 / 16×22 / 8×11 / 4×5; **3736 priors**) |
| Dataset loaders | `widerface_352gray` / `widerface_aug_352gray` in `ai8x-training/datasets/widerface.py` (TARGET 352×256, gray) |
| QAT policy | `ai8x-training/policies/qat_policy_facedet_352.yaml` (start_epoch=4: FP32 adapt 0–3, then QAT) |
| Notebook | `kaggle_setup/kaggle_notebook_352gray.py` |
| Bundle script | `kaggle_setup/prepare_upload_352gray.sh` |

## Recipe (already set in the notebook)
| Knob | Value |
|---|---|
| model / dataset | `ai85tinierssdface352` / `widerface_aug_352gray` |
| init | **warm-start** from 640 FP32-CONT `best.pth` (epoch restamped 0) |
| epochs / lr | 24 / 5e-4, StepLR ÷1.4 every 3 ep |
| QAT | `qat_policy_facedet_352.yaml` — epochs 0–3 FP32 adapt, 4–23 QAT int8 |
| batch size | 16 (352 is ¼ the pixels of 640 → can bump to 32–48 if VRAM allows) |
| data prep | native WIDER → **352×256 grayscale**, in-notebook |

---

## STEP-BY-STEP — what to upload & run

### Step 1 — Build the bundle (local, one command)
```bash
WIDER_NATIVE_ROOT=/mnt/c/Users/Vatsal/WIDER_FACE sh kaggle_setup/prepare_upload_352gray.sh
# -> /tmp/ai8x_kaggle_bundle_352gray.tar.gz  (~1.8 GB: code + 3 native WIDER zips)
```
The script hard-fails if the 352 model / loaders / policy are missing, so a stale tree can't slip through.

### Step 2 — Upload TWO Kaggle datasets
**Upload A — the code+data bundle (NEW):**
1. Kaggle → Datasets → New Dataset.
2. Upload `/tmp/ai8x_kaggle_bundle_352gray.tar.gz`.
3. Name it e.g. **`widerface-on-max-352gray`** → note the slug `<your-user>/widerface-on-max-352gray`.

**Upload B — the warm-start checkpoint** (skip if you already have it as a dataset):
1. New Dataset → upload the **640 FP32-CONT** `best.pth.tar`
   (local: `/mnt/c/Users/Vatsal/model_outputs/640gray_cont/best.pth.tar`).
2. Name it e.g. **`facedet640-fp32cont-ckpt`**.

> So exactly **two things get uploaded**: (A) the 352 bundle tarball, (B) the 640 `best.pth.tar`.

### Step 3 — Point the notebook at your dataset
In `kaggle_setup/kaggle_notebook_352gray.py` set:
```python
DATASET_SLUG = "<your-user>/widerface-on-max-352gray"   # the Step-2A slug
```

### Step 4 — Create the Kaggle notebook
1. Kaggle → Code → New Notebook → paste `kaggle_notebook_352gray.py` (or import the file).
2. **Attach datasets:** the **352 bundle (A)** + the **checkpoint (B)**.
   ⚠️ Do **NOT** also attach the old 640 dataset — its stale code would be picked up
   (the loader grabs the first `ai8x-training/` it finds) and silently break the run.
3. Settings: **Accelerator = GPU T4 ×2**, **Internet = ON**.

### Step 5 — Run
1. **Run All.** The notebook: extracts code → installs deps → applies patches →
   **preps native → 352×256 grayscale** (~10–15 min, once) → warm-starts from `best.pth`
   → trains 24 ep (FP32 adapt → QAT int8) → runs the embedded Easy/Medium/Hard eval.
2. **Save Version → Save & Run All (Commit)** so the checkpoint persists.

### Output
- **`qat_best.pth.tar`** — the deployable INT8 352×256 model (BN-fused + fake-quant).
- Easy/Medium/Hard mAP from the embedded `eval_widerface_difficulty.py`.

---

## After training — deploy (separate, after you download `qat_best.pth.tar`)
The deploy side still needs two 352-specific artifacts I'll generate next:
`networks/facedet352.yaml` (synth config) + a 352 `post_process.h` (3736 priors,
fmap 32×44/16×22/8×11/4×5). Then:
```bash
cd ai8x-synthesis && source venv/bin/activate
python quantize.py qat_best.pth.tar trained/facedet352-q.pth.tar --device MAX78000
python ai8xize.py --verbose --test-dir sdk/Examples/MAX78000/CNN --prefix facedet352 \
  --checkpoint-file trained/facedet352-q.pth.tar --config-file networks/facedet352.yaml \
  --sample-input tests/sample_widerface352gray.npy --device MAX78000 \
  --fifo --overlap-data --compact-data --mexpress --timer 0
```
The 352 KAT (~4× smaller than the 640 one) **fits the chip**, so you verify the CNN
is bit-exact **before** wiring the camera — the only thing the live run then tests is mAP.
The camera app already supports 352×256 (`-DCAP_W=352 -DCAP_H=256`, verified coherent).
