# 640×480 Grayscale Face Detector — Run Configs

New detector **`ai85tinierssdface640`**: 640×480 **grayscale** input (1-ch CHW),
4-scale SSD, built to clear the resolution ceiling that capped the 224 model
(at 224, ~61 % of WiderFace faces are < 8 px → undetectable; at 640 the median
face is ~17 px). Trains **and** deploys at 640 (OV7692 camera native VGA).

Settings mirror **Variant H**: from scratch, FP32, 50 epochs, Adam lr 1e-3 →
/1.4 every 5 epochs (StepLR), wd 0, Tier 2/3 loss (alpha 1, neg_pos 5, NMS 0.4,
focal OFF), match IoU 0.35, curated aug (hflip + photometric + zoom-IN; no
mosaic/expand/blur). H's small-anchor design is baked into the model's
`obj_scales` and the curated aug into the `widerface_aug_640gray` loader.

## Hardware fit (already verified via ai8xize.py)

| Metric | Value |
|---|---|
| Synthesis | **EXIT 0**, no warnings/errors |
| Weight memory | 197,712 B / 442,368 B (**44.7 %**) |
| Bias memory | 440 B / 2,048 B (21.5 %) |
| Data memory | fits 32 KiB/instance (peak ~26 KB at head stage) |
| Latency (est) | ~4.4 M cycles (~44 ms @ 100 MHz) |

Key constraint: in HWC every map costs `H*W*4` B/instance regardless of channel
count, so at the 60×80 small-face head (19,200 B) only ONE such buffer fits per
instance. The model is shaped around this — `fire3`/`fire4` live on disjoint
instance halves, `fire6/7` are 64-ch (not v2's 96/128) to leave room for the
preserved `fire4` buffer, and the 3-layer streaming stem exits at 80×60.

Artifacts: model [ai8x-training/models/ai85net-tinierssd-face-640gray.py](../ai8x-training/models/ai85net-tinierssd-face-640gray.py),
synth config [ai8x-synthesis/networks/facedet640.yaml](../ai8x-synthesis/networks/facedet640.yaml).

## Pipeline (prep is now INSIDE the notebook)

| Step | Artifact | What it does |
|---|---|---|
| 1. Bundle | `kaggle_setup/prepare_upload_640gray.sh` | code + new model/loader + `prepare_wider_direct.py` + **native WIDER_FACE zips** → `/tmp/ai8x_kaggle_bundle_640gray.tar.gz` (~1.8 GB) |
| 2. Upload | — | upload as a Kaggle Dataset, set `DATASET_SLUG` |
| 3. Run | `kaggle_setup/kaggle_notebook_640gray.py` | **unzips native + resizes to 640×480 grayscale on Kaggle**, then trains 640 model from scratch (H recipe) + evals |

The 640×480 grayscale prep is no longer a local step — the notebook discovers the
native WIDER_FACE (the bundled zips, or any attached native dataset) and runs
`prepare_wider_direct.py` itself (idempotent: skips if already prepped).

### Step 1 — Bundle (local)

```bash
sh kaggle_setup/prepare_upload_640gray.sh   # -> /tmp/ai8x_kaggle_bundle_640gray.tar.gz
```
Bundles code + the 3 native zips (`WIDER_train.zip` / `WIDER_val.zip` /
`wider_face_split.zip`, NOT test). Override the source with
`WIDER_NATIVE_ROOT=/path/to/WIDER_FACE`.

*Alternative — skip bundling the data:* if you already have (or attach) a native
WIDER_FACE Kaggle dataset, a **code-only** bundle is enough; the notebook finds
`WIDER_train/`/`WIDER_val/`/`wider_face_split/` under `/kaggle/input`.

### Step 2 — Upload + set slug

1. Upload `/tmp/ai8x_kaggle_bundle_640gray.tar.gz` as a **new** Kaggle Dataset
   (suggested slug `widerface-on-max-640gray`).
2. In `kaggle_notebook_640gray.py` set `DATASET_SLUG` to that slug.

### Step 3 — Run (Kaggle)

1. Notebook settings: Accelerator = GPU T4 ×2, Internet = ON. Attach the dataset.
2. Run All. The notebook: extracts code → installs deps → applies patches →
   **preps 640×480 grayscale data** (~15–20 min, one-time per session) → trains →
   runs the embedded authoritative `eval_widerface_difficulty.py` (Easy/Medium/Hard).
3. **Save Version → Save & Run All (Commit)** so the checkpoint persists.

### Recipe (already set in the notebook)

| Knob | Value | Note |
|---|---|---|
| model | `ai85tinierssdface640` | 640×480×1, anchors baked in (H small-anchor) |
| dataset | `widerface_aug_640gray` | curated aug baked in (no mosaic/expand/blur) |
| init | from scratch | clean run, not a fine-tune |
| epochs / precision | 50 / FP32 (`--qat-policy None`) | QAT is a separate later run |
| optimizer / lr | Adam / 1e-3, StepLR /1.4 every 5 ep | `policies/step_div14_lr.yaml` |
| wd | 0 | H |
| loss | Tier 2/3: alpha 1, neg_pos 5, NMS 0.4, focal OFF | patched at runtime |
| match IoU | 0.35 | patched at runtime |
| batch size | **16** | 640 is ~8× the pixels of 224; bump if VRAM allows |

**Note on batch size / memory:** 640×480 is ~8× the pixels of 224×168. Grayscale
(1-ch vs 3-ch) only trims the input tensor; activations dominate. Start at 16;
if T4 OOMs, drop to 8; if there's headroom, try 24–32.

**Note on difficulty buckets:** the Easy/Medium thresholds use *normalized* face
height, so at 640 they bound different pixel sizes than the 224 baseline. The
threshold-free **Hard (all faces) mAP** is the honest cross-resolution comparison
to the v2 baseline (Easy 13.22 % / Medium 6.31 % / Hard 4.15 % at 224 RGB).

## After training — deploy fit-check (already done, re-run after QAT)

```bash
cd ai8x-synthesis && source venv/bin/activate
python quantize.py <best.pth.tar> /tmp/facedet640-q.pth.tar --device MAX78000
python ai8xize.py --verbose --test-dir <out> --prefix facedet640 \
  --checkpoint-file /tmp/facedet640-q.pth.tar --config-file networks/facedet640.yaml \
  --sample-input <gray_640_sample.npy> --device MAX78000 \
  --fifo --overlap-data --compact-data --mexpress --timer 0
```
