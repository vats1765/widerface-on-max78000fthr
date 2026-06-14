# WIDERFACE on MAX78000FTHR

Real-time multi-face detection on the **MAX78000FTHR** CNN-accelerator board,
trained on **WiderFace** and deployed to the chip's CNN accelerator in INT8.

> ETH Zürich — *Machine Learning on Microcontrollers*, Group 32.
> A study in fitting a face detector into **512 KB of CNN memory, 432 KB of
> kernel memory, and a hard 32-layer ceiling** — and getting it to run live off
> the on-board OV7692 camera.

---

## TL;DR — results

WiderFace validation mAP@0.5 (Easy / Medium / Hard):

| Model | Input | Params | Weight mem | E / M / H | On board |
|---|---|---|---|---|---|
| v1 — TinierSSD fine-tune (ADI VGGFace2 ckpt) | 224×168 RGB | ~272K | 60% | ~4 / ~2 / ~2 | ✓ (single face only) |
| v2 — 4-scale SSD, from scratch | 224×168 RGB | ~345K | 80% | 32.3 / 15.7 / 10.1 | ✓ |
| **640gray — FP32 warm-restart** | 640×480 gray | 198K | 44.7% | **68.5 / 40.0 / 25.3** | ✗ live frame tears |
| **640gray — QAT / INT8** | 640×480 gray | 198K | 44.7% | **67.8 / 42.6 / 27.1** | ✗ live frame tears |
| **352gray — QAT / INT8** ✅ shipped | 352×256 gray | 198K | 44.7% | **44.2 / 21.7 / 13.9** | ✅ **deploys & runs live** |

**The headline:** 640gray is the strongest model on paper (~5× the v2 baseline),
but at 640×480 the CNN drains its FIFO slower than the camera fills it → the live
frame *tears*. **352gray** is the deployable sweet spot: ~1.5× the v2 baseline,
**fits entirely in SRAM (88 KB < 128 KB)** so it sidesteps the streaming race, and
runs at **42 fps / ~132 µJ per frame** on the board.

### Measured on-device performance

| Model | Input | CNN time | FPS | Energy/frame |
|---|---|---|---|---|
| v1 | 224×168 RGB | 47.6 ms | 21 | ~262 µJ |
| **352gray** | 352×256 gray | **23.9 ms** | **42** | **~132 µJ** |
| 640gray | 640×480 gray | ~175 ms (camera-limited) | ~6 | ~962 µJ |

---

## Why we couldn't just deploy a SOTA detector

The MAX78000 CNN accelerator does **not** support depthwise/grouped conv, 5×5 / 7×7
kernels, sigmoid/swish/SiLU/leaky-ReLU, bilinear/arbitrary upsampling, deformable
conv, in-network attention, or networks deeper than **32 hardware layers**. That
rules out essentially every published face detector:

| Detector | Why it can't map |
|---|---|
| RetinaFace-R50 | 50+ layers, FPN upsample |
| RetinaFace-MNet0.25 / YuNet | depthwise conv |
| BlazeFace | 5×5 kernels + depthwise |
| EResFD (92K, the closest fit) | ~80 layers > 32 ceiling |

So the model had to be **designed for the hardware**: standard 1×1/3×3 conv only,
ReLU, ≤32 layers, with the channel widths and feature-map sizes hand-fit to two
**independent** memory budgets:

* **Kernel/weight memory** — 768 mask-words × 64 procs = **432 KB**. Scales with
  *channels × layers*. Caps how wide a layer can be.
* **Data/activation memory** — 8 KB × 64 = **512 KB** (16 × 32 KB tiles). A feature
  map must be ≤ 8,192 px (H×W) per tile to hold a full buffer; otherwise it must be
  *streamed*. Scales with *resolution*.

---

## The journey (and the dead-ends — all here)

The repo keeps the **full experiment matrix**, not just the shipped model:

1. **v1** — fine-tune ADI's `ai85tinierssdface` (VGGFace2) on WiderFace. Domain gap
   (1 aligned portrait → crowds of tiny faces) + 80 px smallest anchor vs 6–11 px
   faces. Detects one frontal face; fails on everything else.
2. **v2** — 4-scale SSD re-trained from scratch, widened (64→96/128) and given a
   new small-face head (1,246 → 6,230 priors). Real but small gains; tiny faces
   still lost at 224.
3. **640gray** — the resolution jump. 640×480 grayscale (OV7692 native, VGA max)
   takes detectable faces from ~6 px to ~12 px median; 61% undetectable at 224 → 29%
   at 640. **Best accuracy by far** — but can't hold a coherent live frame (see
   *deployment* below).
4. **352gray** — the deployable resolution. 352×256 fits the whole frame in SRAM
   (88 KB), so there is **no camera–CNN streaming race**, and CNN time drops to
   ~13 ms. **This is what runs on the board.**

Extra approaches explored (kept under `kaggle/` and the model zoo):

* **Knowledge distillation** from a high-res RGB **RetinaFace-R50 teacher** into the
  640gray student (`*-teacher.py`, `retinaface_teacher.py`, `utils/kd_objectdetection.py`,
  `kaggle/kaggle_notebook_640gray_kd*.py`).
* **EResFD-lite / EResFD-lite32** — adopting a channel-pruned FPN detector from the
  literature; hit the 32-layer wall (faithful port ≈ 80 layers) and the per-processor
  768-mask-word wall (48 ch overflows → narrowed to 32 ch, synthesizes clean).
* **stem640 / v3 / customssd** — streaming-stem and architecture variants.
* Ablations: const-LR, no-aug, warm-start, curated-aug, anchor retunes, FP32-cont,
  QAT — one Kaggle notebook each under `kaggle/`.

---

## Why 640 can't run live — the torn frame

At 224×168 the CNN finishes in ~5 ms ≪ the 33 ms camera period, so there is no race.
At 640×480 the CNN FIFO drain takes ~44 ms > 33 ms: the camera runs ~14% faster than
the CNN consumes lines, a ~59-line backlog overflows the 2-line ping-pong buffer, and
the frame tears into streaks. The fit-check verifies **memory, not timing** — which is
why it wasn't caught until on-device. The fix is to drop resolution to 352 (whole frame
buffers in SRAM) — see `analysis/report_facedet_max78000.md`.

---

## Repository layout

Paths under `ai8x-training/` and `ai8x-synthesis/` **mirror the upstream ADI repos** so
you can copy them straight into fresh clones (see *Reproducing*).

```
ai8x-training/                 # contributions to analogdevicesinc/ai8x-training
  models/                      #   ai85net-* model definitions (v2, 640gray, 352, teacher, eresfd-lite/32, stem640, v3, customssd)
  datasets/widerface.py        #   WiderFace SSD dataset loader
  policies/                    #   LR schedules + QAT policies
  parameters/                  #   SSD anchor / detection params
  scripts/                     #   local finetune / benchmark shell scripts
  utils/kd_objectdetection.py  #   KD loss/utilities for object detection
  *.py                         #   prepare_wider_direct.py, warm_start_v2.py, infer/validate/eval tools
ai8x-synthesis/                # contributions to analogdevicesinc/ai8x-synthesis
  networks/                    #   *.yaml hardware network descriptions (facedet640/352, eresfd, kd, v2/v3, stem640)
  scripts/                     #   gen + quantize shell scripts
  trained/                     #   selected INT8 checkpoints (.pth.tar) — deployable
  tests/                       #   sample input tensors (.npy) for C generation / verification
  sdk/Examples/MAX78000/CNN/   #   generated firmware projects (SOURCE ONLY — build/ & logs excluded)
    facedet640, facedet640_cam, facedet352, facedet_tinierssd, facedet_tinierssd_v2_cam
kaggle/                        # the actual training notebooks (training ran on Kaggle) + run-config notes + eval + dataset-upload scripts
analysis/                      # visualization scripts, the project reports, and key result figures
patches/                       # unified diffs for the few upstream files that were modified (apply on the pinned commits)
NOTICE                         # attribution, upstream commit pins, license notes
```

---

## Reproducing

### 0. Clone the toolchains at the pinned commits

```bash
git clone https://github.com/analogdevicesinc/ai8x-training   && git -C ai8x-training  checkout 0b59a5e
git clone https://github.com/analogdevicesinc/ai8x-synthesis  && git -C ai8x-synthesis checkout 6e7a784
# Follow ADI's setup (Python venv + requirements) for each.
```

### 1. Apply this project's files

Copy the matching folders from this repo over the clones, then apply the upstream patches:

```bash
cp -r ai8x-training/*  <path>/ai8x-training/
cp -r ai8x-synthesis/* <path>/ai8x-synthesis/

cd <path>/ai8x-training
for p in /this/repo/patches/ai8x-training/*.patch; do git apply "$p"; done
cd <path>/ai8x-synthesis
for p in /this/repo/patches/ai8x-synthesis/*.patch; do git apply "$p"; done
```

The patch filenames encode the target path with `/` → `__`
(e.g. `losses_multiboxloss.py.patch` → `losses/multiboxloss.py`).

### 2. Data

Download WiderFace (http://shuoyang1213.me/WIDERFACE/) and prepare the SSD-format
splits with `ai8x-training/prepare_wider_direct.py`. Training itself was run on Kaggle
— the notebooks in `kaggle/` (e.g. `kaggle_notebook_640gray_fp32cont.py`,
`kaggle_notebook_352gray.py`) are the exact drivers, and `kaggle/*_run.md` capture the
command-line configs.

### 3. Train → quantize → synthesize → deploy

* **Train** with the policy/parameter YAMLs in `ai8x-training/policies` & `parameters`.
* **QAT** with `policies/qat_policy_facedet_*.yaml`.
* **Quantize** to INT8 (`ai8x-synthesis/scripts/quantize_facedet640_ai85.sh`).
* **Synthesize** the C project with the matching `ai8x-synthesis/networks/*.yaml`
  (`scripts/gen_facedet640_max78000.sh`) → produces a `sdk/Examples/MAX78000/CNN/<proj>`.
* **Flash** the firmware (the `facedet352` / `*_cam` projects here are the generated
  output, build-artifact-free) onto the MAX78000FTHR via the MSDK.

> KD only: clone https://github.com/biubug6/Pytorch_Retinaface into
> `ai8x-training/models/retinaface/` (the teacher wrapper expects it there).

---

## Included checkpoints (INT8, `ai8x-synthesis/trained/`)

| File | Model |
|---|---|
| `facedet640-qat8.pth.tar` / `-qat8-q.pth.tar` | 640gray, QAT + quantized-for-deploy |
| `facedet352-qat8.pth.tar` / `-q.pth.tar` | 352gray (the shipped model) |
| `ai85-facedet-tinierssd-v2-q.pth.tar` | v2 baseline |
| `ai85-facedet-tinierssd-widerface-qat8-q.pth.tar` | v1 |
| `ai85-eresfd-lite-qat8-q.pth.tar`, `ai85-eresfd-lite32-qat8-q.pth.tar` | EResFD-lite variants |
| `ai85-facedet-kd-qat8-q.pth.tar` | KD student |

`-q` = quantized/packed for `ai8xize.py` deployment; the others are QAT checkpoints
for further training.

---

## Reports & presentation

* `presentation/Group32_WIDERFACE_on_MAX78000FTHR.pdf` — the final project presentation (ETH Zürich, *ML on Microcontrollers*).
* `analysis/report_facedet_max78000.md` — full technical write-up.
* `analysis/report_v2_kaggle_training.md` — the v2 training study.

## License / attribution

This repo holds the project's own contributions. The upstream ADI toolchains
(`ai8x-training`, `ai8x-synthesis`, `msdk`) are Apache-2.0; RetinaFace (the KD teacher,
not vendored) is MIT. See `NOTICE` for commit pins and details.
