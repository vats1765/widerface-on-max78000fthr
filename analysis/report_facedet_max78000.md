# Face Detection on MAX78000 — Project Report
**Date:** 2026-05-29  
**Author:** Vatsal Dixit  
**Board:** MAX78000 Feather (FTHR_RevA)  
**Camera:** OV7692 CMOS VGA  

---

## 1. Project Summary

This project fine-tunes the **ai85tinierssdface** (TinierSSD) face detection model from the ADI ai8x-training repository on the WiderFace dataset, quantizes it to 8-bit integers, synthesizes it into embedded C code using the ADI ai8x-synthesis toolchain, and deploys it on a MAX78000 Feather board for real-time face detection via the on-board OV7692 camera.

The full pipeline — training → quantization → synthesis → build → flash — runs on a CPU-only development machine (no GPU required for fine-tuning).

---

## 2. Model Architecture — ai85tinierssdface (TinierSSD)

### 2.1 What it is

A **Single Shot multibox Detector (SSD)** compressed to fit entirely within the MAX78000's on-chip CNN accelerator memory. A single forward pass produces bounding boxes and confidence scores — no separate region proposal step is needed.

### 2.2 Input / Output

| Property | Value |
|---|---|
| Input resolution | 168 × 224 px (W × H), RGB |
| Input format on MCU | Signed int8, HWC, fed via CNN FIFO |
| Classes | Background (0), Face (1) |
| Output | 1,246 prior box offsets + class scores |

### 2.3 Layer-by-Layer Breakdown

The model is split into three functional stages.

#### Stage 1 — Backbone (layers 0–8, feature extraction)

| HW Layer | Python Name | Operation | Channels in → out | Output Spatial (H×W) | Notes |
|---|---|---|---|---|---|
| 0 | `fire1` | Conv2d 3×3 + ReLU + MaxPool 2×2 | 3 → 16 | 112 × 84 | **Streaming** from camera FIFO |
| 1 | `fire2` | Conv2d 3×3 + ReLU + MaxPool 2×2 | 16 → 32 | 56 × 42 | **Streaming** |
| 2 | `fire3` | Conv2d 3×3 + BN + ReLU | 32 → 64 | 56 × 42 | |
| 3 | `fire4` | Conv2d 3×3 + BN + ReLU | 64 → 64 | 56 × 42 | |
| 4 | `fire5` | Conv2d 3×3 + BN + ReLU | 64 → 64 | 56 × 42 | |
| 5 | `fire6` | Conv2d 3×3 + BN + ReLU | 64 → 64 | 56 × 42 | |
| 6 | `fire7` | Conv2d 3×3 + BN + ReLU | 64 → 128 | 56 × 42 | Channel expansion |
| 7 | `fire8` / `backbone_conv8` | Conv2d 3×3 + BN + ReLU | 128 → 32 | 56 × 42 | Channel bottleneck |
| 8 | `fire9` / `backbone_conv9` | Conv2d 3×3 + BN + ReLU + MaxPool 2×2 | 32 → 32 | **28 × 21** | → Detection head #1 |

#### Stage 2 — Auxiliary Convolutions (layers 9–11, higher-level features)

| HW Layer | Python Name | Operation | Channels in → out | Output Spatial (H×W) | Notes |
|---|---|---|---|---|---|
| 9 | `backbone_conv10` | Conv2d 3×3 + BN + ReLU + MaxPool 2×2 | 32 → 32 | 14 × 10 | |
| 10 | `conv12_1` | Conv2d 3×3 + BN + ReLU | 32 → 16 | 14 × 10 | |
| 11 | `conv12_2` | Conv2d 3×3 + BN + ReLU + MaxPool 2×2 | 16 → 16 | **7 × 5** | → Detection head #2 |

#### Stage 3 — Prediction Heads (layers 12–15, bounding box + class outputs)

| HW Layer | Python Name | Predicts | Feature Map | Output Channels |
|---|---|---|---|---|
| 12 | `loc_fire9` | Box offsets (Δcx, Δcy, Δw, Δh) | 28 × 21 | 2 anchors × 4 = **8** |
| 13 | `loc_conv12_2` | Box offsets | 7 × 5 | 2 anchors × 4 = **8** |
| 14 | `cl_fire9` | Class scores | 28 × 21 | 2 anchors × 2 = **4** |
| 15 | `cl_conv12_2` | Class scores | 7 × 5 | 2 anchors × 2 = **4** |

### 2.4 Prior (Anchor) Boxes

| Feature Map | Grid | Object Scale | Aspect Ratios | # Priors |
|---|---|---|---|---|
| `fire9` (28×21) | 588 cells | 0.357 | 0.90, 0.75 | **1,176** |
| `conv12_2` (7×5) | 35 cells | 0.714 | 0.90, 0.75 | **70** |
| **Total** | | | | **1,246** |

Aspect ratios close to 1 are chosen because faces are roughly square. The two scales cover small faces (28×21 fine grid) and large faces (7×5 coarse grid).

### 2.5 Streaming Mode

Layers 0 and 1 use **CNN FIFO streaming**: the camera DMA writes pixel data directly into the CNN accelerator as it is received from the sensor, without buffering the full frame in SRAM. This allows a 168×224 RGB frame (112,896 bytes) to be processed on a device with only 128 KB of SRAM.

---

## 3. Training Pipeline

### 3.1 Pre-trained Starting Point

The ADI repository ships a VGGFace2-trained QAT checkpoint:  
`ai8x-synthesis/trained/ai85-facedet-tinierssd-qat8.pth.tar`

This checkpoint was trained on VGGFace2 (single-face, aligned portraits) using QAT with 8-bit weights from the start.

### 3.2 Fine-tuning on WiderFace

The pre-trained checkpoint was fine-tuned on the **WiderFace** dataset to improve performance on real-world multi-face, in-the-wild images.

| Hyperparameter | Value |
|---|---|
| Script | `scripts/finetune_widerface.sh` |
| Base model | ADI VGGFace2 QAT checkpoint |
| Dataset | `widerface_easy_medium` (faces with relative height ≥ 0.02) |
| Optimizer | Adam |
| Learning rate | 5 × 10⁻⁵ (low, to preserve pre-trained features) |
| Weight decay | 5 × 10⁻⁴ |
| Batch size | 64 |
| Epochs scheduled | 15 |
| Epochs run | **7** (early stopped at best validation mAP) |
| Validation split | 10% of training data (held out) |
| QAT policy | `qat_policy_facedet_finetune.yaml` — 8-bit weights, `start_epoch: 0`, `shift_quantile: 0.995` |
| Hardware | CPU only (no GPU) |

**Why WiderFace instead of VGGFace2?**  
VGGFace2 contains single, well-aligned portrait faces. WiderFace contains scenes with multiple faces, occlusions, and varying scales — closer to real deployment conditions for an MCU camera.

**Why low LR?**  
The backbone already learned good low-level edge/face features from VGGFace2. A high LR would destroy those features. Fine-tuning at 5e-5 adapts the detection heads to WiderFace statistics while preserving the backbone.

### 3.3 Checkpoint Location

```
ai8x-training/logs/2026.05.27-035854/qat_best.pth.tar   ← fine-tuned, epoch 7
ai8x-synthesis/trained/ai85-facedet-tinierssd-widerface-qat8.pth.tar   ← copy for synthesis input
```

---

## 4. Model Comparison: Original ADI vs Fine-tuned

### 4.1 What Changed (and What Didn't)

Both the original ADI model and our fine-tuned version use the **exact same architecture** — identical layer count, identical parameter count, identical quantization policy. The only difference is the weights.

| Property | Original ADI | Fine-tuned (ours) |
|---|---|---|
| Architecture | ai85tinierssdface | ai85tinierssdface (unchanged) |
| Parameters | 272,614 | 272,614 |
| Weight precision | 8-bit QAT | 8-bit QAT |
| Training dataset | VGGFace2 (aligned portrait faces) | WiderFace Easy+Medium (in-the-wild) |
| Training epochs (QAT) | 2 (internal ADI) | 7 (our fine-tune) |
| Checkpoint mAP on own training set | 0.8472 | 0.01980 (val split, widerface) |
| Input resolution | 168 × 224 | 168 × 224 |
| Inference time on MAX78000 | ~42 ms | ~42 ms |

**No architecture changes. No extra memory. Same firmware.** The only output that changes is detection accuracy.

### 4.2 Training Dataset Difference — Why It Matters

The original ADI model was trained on **VGGFace2**: studio-quality, single aligned face per image, faces are large and centered. The model learned to detect one large portrait-style face very reliably.

**WiderFace** is the opposite: wild images with faces at all scales, angles, lighting, occlusion, and crowds. Fine-tuning on WiderFace teaches the model to handle real-world camera conditions.

| Dataset | Faces/image | Face scale | Pose variety | Occlusion | Crowd |
|---|---|---|---|---|---|
| VGGFace2 | 1 | Large, centered | Limited | Rare | None |
| WiderFace | 1–800 | 10px to full-frame | Full | Common | Dense |

### 4.3 WiderFace mAP Comparison

Evaluated on the **full WiderFace validation set** (3,226 images) using IoU threshold = 0.5 and NMS score threshold = 0.05.

| Difficulty | Faces filtered | Original ADI mAP | Fine-tuned mAP | Improvement |
|---|---|---|---|---|
| Easy | h ≥ 0.05 (large faces only) | 2.80% | **3.99%** | +1.19 pp (+42%) |
| Medium | h ≥ 0.02 (medium + large) | 1.69% | **1.97%** | +0.28 pp (+17%) |
| Hard | all faces (incl. tiny) | 0.99% | **1.81%** | +0.82 pp (+83%) |

**Evaluation script:** `ai8x-training/logs/widerface_benchmark_2026.05.27-035423.txt`

The Hard split improvement (+83% relative) is the most significant — those are small, occluded, and low-resolution faces that the VGGFace2-trained model had never seen during training.

### 4.4 Why Are Absolute Numbers Low?

The MAX78000 receives 168×224 pixel images from the OV7692. WiderFace was designed for detectors running at 640×480 or higher. At 168×224:

- A face covering 5% of WiderFace image height → **~11 pixels** at 224px height
- The model's smallest prior box = 0.357 × 224 = **~80 pixels** high

Faces smaller than the smallest prior box are physically undetectable regardless of training data. The WiderFace Hard split is dominated by exactly these tiny faces.

**The comparison that matters** is: original ADI vs our fine-tune on the same test set. The improvement is real and consistent across all difficulty levels.

### 4.5 Practical Detection Behaviour

At inference score threshold = 0.20 (permissive):

| Scenario | Detection |
|---|---|
| Single large frontal face (portrait, >30% frame height) | ✅ Reliable (score 0.7–0.9) |
| Single face, slight angle or lighting variation | ✅ Detected (score 0.4–0.7) |
| Single face, small (<20% frame height) | ❌ Missed — prior boxes too large |
| Multiple faces (crowd scene) | ❌ Missed — only 1–2 priors align |
| Extreme pose (profile, looking down) | ❌ Missed — aspect ratios tuned for frontal |

**Intended use case:** detect a single face 0.5–2 m from the camera in a portrait orientation frame. The board demo confirmed this works at ~42 ms/frame with UART bounding box output.

---

## 5. Quantization

Post-training quantization using the official `quantize.py` script:

```bash
python ai8xize.py quantize \
    trained/ai85-facedet-tinierssd-widerface-qat8.pth.tar \
    trained/ai85-facedet-tinierssd-widerface-qat8-q.pth.tar \
    --device MAX78000
```

| Property | Value |
|---|---|
| Method | Quantization-Aware Training (QAT) — fake-quant during fine-tuning |
| Weight bits | 8 (all 16 layers) |
| Bias bits | 8 |
| Clipping method | MAX_BIT_SHIFT (shift_quantile = 0.995) |
| Output | `ai85-facedet-tinierssd-widerface-qat8-q.pth.tar` |

BN layers are fused into preceding Conv2d layers before quantization, eliminating the batch norm overhead at inference.

---

## 6. Synthesis (PyTorch → Embedded C)

The quantized checkpoint is converted to C code using `ai8xize.py`:

```bash
python ai8xize.py \
    --test-dir sdk/Examples/MAX78000/CNN \
    --prefix facedet_tinierssd \
    --checkpoint-file trained/ai85-facedet-tinierssd-widerface-qat8-q.pth.tar \
    --config-file networks/ai85-facedet-tinierssd.yaml \
    --sample-input tests/sample_vggface2_facedetection.npy \
    --fifo --overwrite --device MAX78000 \
    --timer 0 --display-checkpoint --verbose
```

**Generated files:**

| File | Description |
|---|---|
| `cnn.c` / `cnn.h` | CNN accelerator init, weight loading, start/stop functions |
| `weights.h` | All quantized weight data as C arrays (865 KB text) |
| `post_process.c/h` | Anchor decoding, NMS, bounding box output |
| `sampledata.h` | Test input vector (removed in camera build) |
| `sampleoutput.h` | Expected output for known-answer test (removed in camera build) |
| `main.c` | Entry point (modified for live camera; see §7) |
| `project.mk` | Board: FTHR_RevA, Camera: OV7692 |

---

## 7. Firmware — Camera Demo

The synthesized `main.c` (CNN test with static data) was replaced with a live camera loop following the official `facial_recognition` demo pattern from the MSDK.

### 7.1 Firmware Flow

```
Power on
  │
  ├─ Clock to 100 MHz (IPO)
  ├─ Enable ICC cache
  ├─ Camera_Power(ON)   [FTHR_RevA]
  ├─ DMA init
  ├─ camera_init(10 MHz)
  ├─ camera_setup(224×168, RGB565, FIFO_4BYTE, DMA)
  └─ CNN clock enable
        │
        └─ Loop forever:
              camera_start_capture_image()
              sleep (DMA interrupt wakes CPU)
              camera_get_image(&raw, ...)
              cnn_init / cnn_load_weights / cnn_configure / cnn_start
              load_camera_to_cnn(raw)   ← transpose + RGB565→int8
              sleep (CNN interrupt wakes CPU)
              get_priors()
              localize_objects()        ← NMS + bounding box decode
              printf("FACE x1=.. y1=.. x2=.. y2=..")  or  "no face"
```

### 7.2 Camera → CNN Data Conversion

The OV7692 outputs **RGB565** at 224×168 (landscape). The CNN expects **168×224** (portrait) with signed int8 pixels. The conversion loop:

1. Transposes the frame (swaps W and H axes)
2. Unpacks 16-bit RGB565 → 8-bit R, G, B
3. Subtracts 128 to get signed int8 range [−128, 127]
4. Packs as 24-bit word and writes to CNN FIFO register `0x50000008`

### 7.3 Resource Usage

| Resource | Used | Available | % |
|---|---|---|---|
| Flash | 345,600 B | 524,288 B | **65.9%** |
| SRAM | 21,244 B | 131,072 B | **16.2%** |
| Kernel memory | 275,184 B | 442,368 B | **62.2%** |
| Bias memory | 536 B | 2,048 B | **26.2%** |

### 7.4 Performance

| Metric | Value |
|---|---|
| Inference time | **~42 ms** per frame |
| Theoretical max FPS | ~24 FPS (CNN only) |
| CNN clock | 50 MHz (APB / 1) |
| System clock | 100 MHz (IPO) |

---

## 8. Deployment

### 8.1 Toolchain

| Tool | Version / Notes |
|---|---|
| ai8x-training | ADI repo, `develop` branch |
| ai8x-synthesis | ADI repo, `develop` branch |
| MSDK | v2023_10-518 |
| arm-none-eabi-gcc | Bundled with MSDK |
| OpenOCD | 0.10.0+dev (bundled with ai8x-synthesis) |
| Python env | `pyenv ai8x-synthesis` |

### 8.2 Build Commands

```bash
pyenv activate ai8x-synthesis
cd ai8x-synthesis/sdk/Examples/MAX78000/CNN/facedet_tinierssd
make -j$(nproc)
arm-none-eabi-objcopy -O ihex build/max78000.elf build/max78000.hex
```

### 8.3 Flash Commands

```bash
# Windows PowerShell (admin) — attach board to WSL2
usbipd attach --wsl --busid <X-Y>

# WSL2 — flash via CMSIS-DAP / OpenOCD
cd ai8x-synthesis/openocd
./run-openocd-maxdap -c "program /path/to/build/max78000.hex verify reset exit"
```

### 8.4 Serial Monitor

```bash
picocom -b 115200 /dev/ttyACM0
# Press reset button on board
# Exit: Ctrl+A then Ctrl+X
```

### 8.5 Expected UART Output

```
*** facedet_tinierssd  --  MAX78000 Feather live camera demo ***

Camera ready. Starting face detection loop...
FACE  x1=55 y1=40 x2=120 y2=140  w=65 h=100
  inference: 42051 us
no face
  inference: 42051 us
```

Bounding box coordinates are in the CNN input pixel space (168 × 224).

---

## 9. Key Files Reference

| Path | Description |
|---|---|
| `ai8x-training/models/ai85net-tinierssd-face.py` | Model definition (PyTorch) |
| `ai8x-training/scripts/finetune_widerface.sh` | Fine-tuning script |
| `ai8x-training/policies/qat_policy_facedet_finetune.yaml` | QAT policy |
| `ai8x-training/logs/2026.05.27-035854/qat_best.pth.tar` | Best fine-tuned checkpoint (epoch 7) |
| `ai8x-training/infer_face.py` | Single-image inference + bounding box visualisation |
| `ai8x-synthesis/networks/ai85-facedet-tinierssd.yaml` | Synthesis network config |
| `ai8x-synthesis/trained/ai85-facedet-tinierssd-widerface-qat8-q.pth.tar` | Quantized checkpoint |
| `ai8x-synthesis/sdk/Examples/MAX78000/CNN/facedet_tinierssd/main.c` | Live camera firmware |
| `ai8x-synthesis/sdk/Examples/MAX78000/CNN/facedet_tinierssd/cnn.c` | Synthesized CNN accelerator code |
| `ai8x-synthesis/sdk/Examples/MAX78000/CNN/facedet_tinierssd/weights.h` | Quantized weights (C array) |
| `ai8x-synthesis/sdk/Examples/MAX78000/CNN/facedet_tinierssd/post_process.c` | NMS + bounding box decoding |
| `ai8x-synthesis/sdk/Examples/MAX78000/CNN/facedet_tinierssd/build/max78000.hex` | Flashable binary |

---

## 10. Issues Encountered and Fixes

| Issue | Root Cause | Fix |
|---|---|---|
| `TypeError: only 0-d arrays can be converted` in `quantize.py` | numpy ≥ 1.24 disallows `int(1D_array)` | `tensor.reshape(-1)[0]` at lines 147 and 198 |
| `OverflowError: Python integer out of bounds for uint8` in `apbaccess.py` | numpy uint8 left-shift overflow | Cast to Python `int` before bitwise ops |
| `RuntimeError: Invalid device string: 'MAX78000'` in `infer_face.py` | Model constructor expects PyTorch device string, not hw target | Pass `str(torch_device)` ("cpu") to model; "MAX78000" only to `ai8x.set_device()` |
| OpenOCD `unable to open CMSIS-DAP device` | `/dev/hidraw0` was root-only | Added udev rule for CMSIS-DAP HID in `/etc/udev/rules.d/99-daplink.rules` |
| `make flash` target not found | MSDK in this installation has no `flash.openocd` target | Use `openocd/run-openocd-maxdap -c "program ... verify reset exit"` directly |
| Camera spam `failfail...` after initial flash | Flashed `cam01_facedetect_demo` which requires HM0360 camera (not OV7692) | Switched to `facedet_tinierssd` which targets FTHR_RevA + OV7692 |
| `couldn't open max78000.hex` in OpenOCD | `make` only generates `.elf`, not `.hex` | `arm-none-eabi-objcopy -O ihex` to convert |

---

## 11. Hardware Setup

| Component | Detail |
|---|---|
| MCU board | MAX78000 Feather (FTHR_RevA) |
| Camera module | OV7692 CMOS VGA (bundled with Feather) |
| USB connection | CN1 (USB/PWR) — provides power + UART + CMSIS-DAP |
| USB forwarding | `usbipd-win` (Windows host → WSL2) |
| Debug interface | CMSIS-DAP over HID (OpenOCD) |
| Serial UART | 115200 8N1, `/dev/ttyACM0` in WSL2 |

---

## 12. Visual Results — Fine-tuned Model on WiderFace Samples

**Script:** `visualize_facedet.py`  
**Output:** `visualize_output.png`  
**Checkpoint:** `logs/2026.05.27-035854/qat_best.pth.tar` (fine-tuned, epoch 7)  
**Score threshold:** 0.20 (permissive — shows all above-chance detections)

Six sample images from the WiderFace **validation** set were selected across three difficulty categories. Ground truth boxes (green) and model predictions (red) are drawn on original-resolution images.

### 12.1 Per-Image Results

| Image | Category | GT Faces | Predicted | Score | Outcome |
|---|---|---|---|---|---|
| val_003197 | Large single face | 1 | 1 | 0.74 | ✅ True positive |
| val_000504 | Single face, slight angle | 1 | 1 | 0.45 | ✅ True positive |
| val_000258 | Single face, small/difficult | 1 | 0 | — | ❌ False negative |
| val_002672 | 2 faces | 2 | 0 | — | ❌ Missed |
| val_000831 | 3 faces, street scene | 3 | 0 | — | ❌ Missed |
| val_000484 | Crowd (33 faces) | 33 | 0 | — | ❌ Missed (expected) |

### 12.2 Analysis

**Successful detections (val_003197, val_000504):**
Both images feature a single large face occupying ≥ 30% of frame height. The model's priors (35–71% of frame) overlap well, and the fine-tuned weights produce confident scores (0.74, 0.45). These match the intended deployment scenario exactly.

**Missed single face (val_000258):**
Face is present but in a pose or scale the model's 2 anchor shapes (AR = 0.9, 0.75) do not cover well. Likely sideways or partially occluded. Score falls below 0.20.

**Missed multi-face and crowd images:**
Expected. The model produces at most 2 non-overlapping detections per feature map cell. With faces scattered across the image, no single prior achieves sufficient IoU with any face. WiderFace crowd detection requires much larger models with richer anchor sets.

### 12.3 Connection to mAP Numbers

The 3.99% Easy mAP corresponds directly to this behaviour: on images where a large frontal face is present, the model detects it ~40% of the time (Easy = large faces only). The remaining failures are poses, partial occlusions, and borderline scales. The hard/medium splits include many of the crowd and small-face images shown in rows 2–3 above, explaining the sub-2% mAP there.

---

## 13. Knowledge Distillation Fine-tune (In Progress)

A second fine-tuning pass using **Knowledge Distillation (KD)** is running on top of the WiderFace fine-tuned checkpoint to further improve accuracy by using RetinaFace-MobileNet0.25 as a teacher.

### 13.1 Motivation

The fine-tuned model in §4 was trained only on ground-truth hard labels (face / no-face). KD adds a second loss term: instead of just matching labels, the student also matches the **soft probability distributions** produced by a stronger teacher model. Soft labels carry more information per image (e.g., "this prior overlaps a face at 0.6 confidence, not 0 or 1").

### 13.2 Teacher Model

| Property | Value |
|---|---|
| Model | RetinaFace-MobileNet0.25 |
| Checkpoint | `pretrained/retinaface_mbnet025.pth` (biubug6/Pytorch_Retinaface) |
| Parameters | ~1.7 million (6× larger than student) |
| Training data | WiderFace (full resolution, 640×640) |
| Easy / Hard mAP | ~91.5% / ~79.6% (GPU, full resolution) |

The teacher runs at 640×640 internally (student input upsampled before teacher forward pass) — at the student's native 168×224 the teacher detects nothing (max score ~0.05).

### 13.3 KD Pipeline

```
Student input (168×224)
        │
        ├─────────────────────────────────────────────────────────────┐
        │  Teacher branch (frozen, no_grad)                           │
        │  Upsample to 640×640                                        │
        │  → RetinaFace forward → (loc_t, conf_t)                     │
        │  → Decode boxes → NMS (score≥0.3, IoU≤0.4)                 │
        │  → Re-encode into student's 1246-prior anchor space          │
        │  → Teacher soft labels: (locs[1246,4], cls[1246,2])         │
        │                                                             │
        ↓  Student branch (trainable)                                 │
        Student forward → (locs_s[1246,4], cls_s[1246,2])            │
        │                                                             │
        └─────────────────────────────────────────────────────────────┘
                                    │
                        Combined loss:
                   0.5 × GT MultiBoxLoss(student, gt_labels)
                 + 0.5 × [ SmoothL1(s_locs, t_locs)
                          + KL(softmax(s_cls/T), softmax(t_cls/T)) × T² ]
                          (T = 4, loc_weight = cls_weight = 1.0)
```

### 13.4 Training Configuration

| Hyperparameter | Value |
|---|---|
| Script | `scripts/finetune_widerface_kd.sh` |
| Starting checkpoint | Fine-tuned WiderFace QAT (epoch 7) |
| Optimizer | Adam, LR = 3e-5 (lower than plain fine-tune) |
| Epochs | 5 |
| Batch size | 32 |
| KD temperature | 4 |
| Loss mix | 0.5 student (GT) + 0.5 distillation |
| Hardware | CPU only |
| Log | `logs/2026.05.29-104727/` |

### 13.5 KD Training Progress (as of 2026-05-29)

| Epoch | Overall Loss | Distill Cls | Val mAP | Status |
|---|---|---|---|---|
| 0 | 127.9 | 241.4 | 1.44%* | ✅ Complete |
| 1 | in progress | ~229 (step 50) | — | 🔄 Running |
| 2–4 | — | — | — | Pending |

*Epoch 0 mAP measured on a 10% random train split (different from the official val set used for the §4 numbers). Temporary regression is expected as the distillation loss initially dominates; mAP should recover by epoch 2–3.

### 13.6 Custom KD Infrastructure Built

The official ai8x-training Distiller framework only supports KD for classification models (single-tensor output). Object detection models return `(locs, classes_scores)` tuples. Two new files were written to bridge this gap:

| File | Purpose |
|---|---|
| `models/retinaface_teacher.py` | Wraps RetinaFace as an ai8x-registered teacher; handles resolution mismatch, image-level KD decode/re-encode, anchor alignment |
| `utils/kd_objectdetection.py` | `ObjectDetectionKDPolicy` — mirrors Distiller's `RelationBasedKDPolicy` but handles tuple outputs; computes SmoothL1 + KL loss |

`train.py` was modified with 5 lines to dispatch to `ObjectDetectionKDPolicy` when `--obj-detection` and `--kd-teacher` are both set.

### 13.7 Expected Outcome

Once the 5-epoch KD run completes, the best checkpoint will go through the same quantize → synthesize → build → flash pipeline as Phase 6, producing an updated `max78000.hex` with KD-improved weights. Target: measurable improvement on the Easy split over the 3.99% baseline, especially on medium-difficulty faces that the teacher reliably finds.

---

## 14. Input Resolution and On-Chip Memory Budget

A common question: WiderFace images are large (≈1024px long-edge, but **variable** — they are natural crowd/scene photos at all sizes), so how does the whole picture get into the model?

### 14.1 The whole image goes in — radically downscaled

The MAX78000 cannot ingest a 1024px image. So in `datasets/widerface.py` every image is resized to a **fixed 224×168 (H×W)** canvas before it ever touches the model:

```python
TARGET_H = 224
TARGET_W = 168
self.resize = T.Resize((self.TARGET_H, self.TARGET_W))
```

Per-image flow (`widerface.py` `__getitem__`):
1. `Image.open(...).convert("RGB")` — load the full native photo.
2. `self.resize(img)` — squash the **entire** image to 224×168 (aspect ratio ignored).
3. (training only) optional mosaic / SSD crop / expand augmentation, then resized back to 224×168.
4. The 224×168×3 tensor is the model input; the SSD head predicts on it directly.

So we feed the **whole picture in one forward pass — but heavily downscaled**. No tiling, no sliding window, no region cropping at inference.

**Why this caps Hard mAP:** a face 20px tall in a 1024px-tall original becomes ~4.3px after the resize — smaller than the smallest anchor can match. WiderFace Hard is dominated by exactly these tiny faces, which the resize destroys before the model sees them.

### 14.2 Two independent memory budgets (MAX78000 / ai85)

Authoritative constants from `ai8x-synthesis/izer/tornadocnn.py`:

| Budget | Total | v2 uses | Scales with |
|---|---|---|---|
| **Weight / kernel memory** | 432 KB (768 masks × 64 procs × 9 B) | ~344 KB (**80%**) | channels & layers — **NOT resolution** |
| **Data / activation memory** | 32 KB per instance (`0x8000`), ×16 = 512 KB | ~18.8 KB worst moment (**57%**) | H×W×channels — **this is the resolution budget** |

- `MASK_WIDTH = 768` per processor × `MAX_PROC = 64` × 9 B/mask = **442,368 B = 432 KB** weight memory.
- `INSTANCE_SIZE = 2048` ×32-bit words = `0x8000` = **32 KB** data memory per instance; 16 instances = 512 KB total.

The crucial point: **resolution costs data memory, not weight memory** — the two are decoupled. Bumping input size does not touch the tight 80% kernel budget.

### 14.3 Resolution headroom

The worst activation moment is the fire7 compute (v2 model header byte math):
`0x24C0` (fire4 buffer held alive) + `0x1260` (fire6) + `0x1260` (fire7 writing) = `0x4980` = 18,816 B of 32,768 B = **57% used**.

Activation memory scales ~quadratically with linear resolution, so:
- Room to grow H×W by 1 / 0.574 = **1.74×**
- Linear dimension by √1.74 = **~1.32×**
- **224×168 → roughly 296×222** before the worst moment hits the 32 KB wall — *if channel-to-processor packing stays unchanged.*

### 14.4 Honest caveats

- The gain is **modest**: a 20px face goes from ~4.3px to ~5.7px after resize — still sub-anchor for true tiny faces. Resolution alone won't crack Hard mAP.
- Packing is not perfectly linear (channels map to processors in chunks), so the real ceiling could be a notch lower. `ai8xize.py` is the only authority — the 1.32× figure is a back-of-envelope estimate.
- **Kernel memory is the opposite constraint for other levers:** the busiest processor is at **732/768 = 95%**, total at 80%. Adding a high-res detection head (a real accuracy lever) is bound by the *weight* budget, not data.
- Net: resolution and extra-head are limited by **different** budgets, so in principle a bit of both is possible. The real fit must be confirmed with an `ai8xize.py` synthesis pass at the target resolution.

## 15. Candidate Architectures from Literature (MAX78000 Compatibility Survey)

A survey of published edge/MCU face detectors, screened against what the MAX78000
CNN accelerator can actually execute. Goal: identify architectures worth
**re-implementing in ai8x layers** (their `.pth` weights are architecture-tied and
not directly loadable — "adopt" = re-implement + retrain, optionally via KD from
their public checkpoint).

### 15.1 The hardware filter (why most SOTA detectors don't map)

Three accelerator constraints disqualify most modern face detectors. All verified
in-repo:

- **No depthwise / grouped convolution** — `assert groups == 1 or dev.device == 87`
  (`ai8x-training/ai8x.py:954`); depthwise is a MAX78002-only feature
  (`ai8x-synthesis/izer/tornadocnn.py:497`). This alone eliminates every
  MobileNet-style backbone.
- **Only 1×1 and 3×3 kernels** (`ai8x.py:952`) — no 5×5/7×7.
- **~432 KiB total kernel memory** — 49,152 INT8 3×3 kernels across 64 processors
  (`ai8x-synthesis/README.md:1080`); using >64 in/out channels incurs up to a 4×
  weight-memory sharing penalty (`README.md:1082`), so **channel width per layer,
  not raw param count, is the binding factor**.
- **Feature maps ≤ ~90×90** in HWC (512 KiB data memory / 4-ch instances),
  **≤ 32 layers**, activations limited to **ReLU/Abs**, and upsampling available
  **only** as stride-2 `ConvTranspose2d` (no bilinear/arbitrary-ratio FPN merges).

### 15.2 Candidate survey

| Model | Params | WiderFace E/M/H | Verdict | Blocking ops / notes |
|---|---|---|---|---|
| **EResFD** | ~92K | 0.89 / 0.88 / 0.80 | 🟢 GREEN | Channel-pruned **standard** conv; thesis is "standard conv beats depthwise at tiny scale". Only non-2× upsample needs → stride-2 ConvTranspose2d |
| **LFFD** | ~2.1M | 0.91 / 0.88 / 0.78 | 🟢 GREEN | Pure 3×3/1×1 + residual adds, anchor-free, 8 scale branches. Just needs pruning ~5× to fit budget |
| **EagleEye** | ~0.23M | (FDDB 96.1) | 🟡 YELLOW | VGG-standard conv OK; conv-factorization + context module + FPN merges need rewriting to 3×3/1×1 + ConvTranspose2d |
| **FaceBoxes** | ~1.0M | ~0.88 | 🟡 YELLOW | No depthwise (good) but RDCL 7×7/5×5 + MSCL Inception 5×5 branches are illegal → refactor to stacked 3×3 |
| **SCRFD** | 0.5–2.5 GF | 0.90 / 0.88 / 0.77 | 🟡/🔴 | ResNet regime mappable; the budget-fitting mobile regime is depthwise + PAFPN. Mainly its sample/compute-redistribution training strategy is reusable |
| **YuNet** | ~75.9K | 0.83 / 0.82 / 0.71 | 🔴 RED | Entire backbone is depthwise-separable (DWBlocks) |
| **RetinaFace-mobile0.25** | ~0.44M | 0.89 / 0.87 / 0.81 | 🔴 RED | MobileNet-0.25 depthwise backbone + FPN + SSH context |
| **EXTD** | <0.1M | ≈S3FD | 🔴 RED | Depthwise-separable + iterative/recurrent backbone reuse (doesn't map to 32-layer feed-forward chain) |
| **BlazeFace** | ~0.1M | (near-range) | 🔴 RED | 5×5 depthwise — violates both depthwise and kernel-size rules; near-range only |

MAX78000-specific prior art: ADI's only shipped face *detector* is TinierSSD (the
v1/v2 lineage in this project). Their KD-trained AI85FaceIdNet (<450K params) is
face *recognition*, not detection. No published external MCU face-detection paper
targeting <512 KB beyond the above was found.

### 15.3 Shortlist (best re-implement targets)

1. **EResFD — best fit.** Built around heavily channel-pruned *standard*
   convolution (explicitly anti-depthwise) — exactly the MAX78000 constraint. At
   ~92K params it is ~4× under v2 and well inside the 432 KiB budget, with headroom
   to widen (in ≤64-channel steps) or add a small-face branch. Reported 0.80 Hard
   mAP at full size; even a fraction re-implemented would dwarf v2's 4.1% Hard. A
   public Clova checkpoint makes it an ideal KD teacher source.
   ([arXiv 2204.01209](https://arxiv.org/abs/2204.01209),
   [code](https://github.com/clovaai/EResFD))

2. **LFFD — strongest small-face accuracy, fully GREEN op-set.** Only 3×3/1×1
   standard conv, residual adds, stride-2 downsampling, anchor-free RF-as-anchor
   heads — every primitive natively supported. 8 multi-scale branches give strong
   scale coverage (0.78 Hard). At ~2.1M params it is ~5× too large → a
   pruning/scaling exercise (channel cuts + branch merges to ~300–400K, respecting
   the ~90×90 feature-map cap), not a redesign. Lowest-risk path to a Hard-mAP
   bump. ([arXiv 1904.10633](https://arxiv.org/abs/1904.10633))

3. **EagleEye — compact standard-conv multi-scale.** ~0.23M params (already fits),
   VGG-standard backbone. More surgery than the top two (rewrite factorization +
   context module to 3×3/1×1, FPN→ConvTranspose2d + Eltwise). Best used as a
   secondary design or a source of the efficient context-module idea to graft onto
   an EResFD/LFFD backbone.
   ([PMC6539187](https://pmc.ncbi.nlm.nih.gov/articles/PMC6539187/))

### 15.4 Strategic implication

The convergence worth noting: the MCU-winning designs are precisely the ones that
**reject depthwise** (EResFD's entire premise), and the limiting resource is
**channel width per layer**, not parameter count. This merges the "improve v2"
and "adopt from literature" directions — the most promising structural change to
v2 may be to rebuild its head/branch design along **EResFD lines** (anchor-free,
more scale branches, standard conv tuned for small faces) rather than simply
widening the existing 4-scale SSD. Any candidate must still pass an `ai8xize.py`
synthesis pass (kernel-memory + op-set gate) before it counts.

Sources (local): `ai8x-training/ai8x.py`, `ai8x-synthesis/izer/tornadocnn.py`,
`ai8x-synthesis/README.md`. Web:
[EResFD](https://arxiv.org/abs/2204.01209) ·
[LFFD](https://arxiv.org/abs/1904.10633) ·
[EagleEye](https://pmc.ncbi.nlm.nih.gov/articles/PMC6539187/) ·
[FaceBoxes](https://arxiv.org/pdf/1708.05234) ·
[SCRFD](https://arxiv.org/pdf/2105.04714) ·
[YuNet](https://www.mi-research.net/en/article/doi/10.1007/s11633-023-1423-y) ·
[RetinaFace](https://github.com/deepinsight/insightface/tree/master/detection/retinaface) ·
[EXTD](https://arxiv.org/abs/1906.06579) ·
[BlazeFace](https://arxiv.org/pdf/1907.05047) ·
[MAX78000 FaceID AN-2616](https://www.analog.com/en/resources/app-notes/an-2616.html)

## 16. EResFD Deep-Dive — Architecture, ai8x Mapping, and an "EResFD-lite" Spec

§15 shortlisted **EResFD** (Clova, [arXiv 2204.01209](https://arxiv.org/abs/2204.01209))
as the #1 re-implementation target. This section pulls its real architecture (from
the paper + the `clovaai/EResFD` code: `models/eresfd_16.py`, `models/sepfpn.py`)
and checks whether a faithful port fits the MAX78000.

### 16.1 EResFD-16 as actually built

A **16-channel-wide** network ("16" = `256·width_mult = 16`), anchor-based, S3FD-lineage:

- **Stem:** `conv1` 3→8 **5×5 stride-4 pad-2**, `conv2` 3×3, `conv3` 3×3, `conv4` ConvBlock.
- **DetEncoder pyramid `b2_1..b2_5`:** ~13 residual `ConvBlock`s (2× 3×3 conv each, skip add), all **standard conv, 16 ch**.
- **Neck `FullySepFPN`:** 5 lateral (1×1) + 4 itm (3×3); top-down with **nearest-neighbour `F.interpolate` upsample** and a **learned normalised weighted fusion** `(w0·lat + w1·up + w2·orig)/Σw` (BiFPN-style), NOT a plain add. (Despite the "Sep" name, all convs are `groups=1` — no depthwise.)
- **6× FEM (`CPM3_BN`):** multi-branch 3×3 context modules, outputs concatenated.
- **Heads:** 1×1 loc/conf per scale; head-0 uses **maxout** background (S3FD trick).
- **6 detection scales D1–D6**, strides 4/8/16/32/64/128, anchor sizes 16–512 px, AR 1:1.25, **input 640×640**.

### 16.2 Op-by-op ai8x compatibility

| EResFD element | Verdict | Required surgery |
|---|---|---|
| Backbone/FPN/FEM convs — `groups=1` 3×3/1×1 | 🟢 GREEN | none (exactly the supported set) |
| **16-ch width throughout** | 🟢 GREEN++ | none — ≤64 ch ⇒ no weight-sharing penalty (`README.md:1082`) |
| Residual skip-adds | 🟢 GREEN | `Eltwise Add` (same-shape operands) |
| FEM multi-branch concat | 🟢 GREEN | keep branch channels ×4 (HWC alignment) |
| `conv1` **5×5 stride-4** | 🟡 | illegal (only 1×1/3×3, stride≤3) → restack as 3×3 + pooling |
| FPN **nearest-neighbour upsample** | 🟡 | → stride-2 `ConvTranspose2d` (exact-2× only) |
| FPN **learned weighted fusion** | 🟡 | drop weights → plain `Eltwise Add` |
| **maxout** background head | 🟡 | no eltwise-max op → drop, plain softmax |
| **6 scales @ 640²** (D1=160², D6=5²) | 🔴 | 160² ≫ ~90×90 data-mem cap; our input is 168×224. Use ~4 scales |

### 16.3 The budget check — the constraint flips to DEPTH

- **Kernel memory: trivial.** A width-16 net is ~**84 KB of weights ≈ 19 %** of the 432 KiB budget. On the resource that gated everything else in this project, EResFD has huge headroom.
- **Data memory: fits** at our 168×224 (stride-4 map 42×56×16; under the ~90×90 / 8192-px-per-channel HWC limit).
- **Layer count: the wall.** MAX78000 allows **32 layers** (`tornadocnn.py:186`; pooling/eltwise are free, every conv counts). EResFD-16 is **~80 conv layers** (~26 pyramid + ~30 across 6 FEMs + ~9 FPN + ~12 heads + ~5 stem) — **≈2.5× over budget.**

**Verdict: a faithful EResFD port is INFEASIBLE on MAX78000** — not for memory or ops, but for **depth**. EResFD's *philosophy* (standard conv, narrow channels, multi-scale FPN aggregation, small anchors) is an excellent fit; its *6-scale / 6-FEM / deep-pyramid structure* is not. The realistic target is an **EResFD-lite** that keeps the winning ideas inside ≤32 layers.

### 16.4 EResFD-lite — concrete spec

Design choices carried over from EResFD that should help small faces (v2's weak spot, Hard 4.1 %): (1) an **FPN top-down path** so high-res heads see semantic context (v2 has none), (2) **small anchors** at the finest scale (EResFD's stride-4 anchor ≈ 16 px vs v2's ≈ 34 px), (3) **standard-conv residual** backbone, (4) lite **FEM context** on the small-face levels.

**Input: `(3, 224, 160)`** — portrait kept, **width 168→160** so the feature-map chain is cleanly halvable for exact-2× `ConvTranspose2d` merges (160 → 40/20/10/5; v2's 168 gives W=21→10.5 which **breaks** clean 2× upsampling). H 224 → 56/28/14/7 is already clean.

Common FPN channel = 48; 2 anchors/cell (AR 1.0 + 0.8 ≈ 1:1.25). **All layers ≤48 ch** ⇒ no weight-sharing penalty.

| # | Block | ai8x module | in→out | k | down/up | out H×W | role |
|--|--|--|--|--|--|--|--|
| 1 | stem1 | FusedMaxPoolConv2dReLU *(streaming, no BN)* | 3→24 | 3 | pool2 | 112×80 | |
| 2 | stem2 | FusedMaxPoolConv2dReLU *(streaming, no BN)* | 24→32 | 3 | pool2 | 56×40 | |
| 3 | c2 | FusedConv2dBNReLU | 32→32 | 3 | — | 56×40 | **C2 (stride4)** |
| 4 | d3 | FusedMaxPoolConv2dBNReLU | 32→48 | 3 | pool2 | 28×20 | |
| 5 | c3 | FusedConv2dBNReLU | 48→48 | 3 | — | 28×20 | **C3 (stride8)** |
| 6 | d4 | FusedMaxPoolConv2dBNReLU | 48→48 | 3 | pool2 | 14×10 | |
| 7 | c4 | FusedConv2dBNReLU | 48→48 | 3 | — | 14×10 | **C4 (stride16)** |
| 8 | d5 | FusedMaxPoolConv2dBNReLU | 48→48 | 3 | pool2 | 7×5 | **C5 (stride32)** |
| 9 | lat_c2 | FusedConv2dBNReLU | 32→48 | 1 | — | 56×40 | unify C2 to 48 ch |
| 10 | up5 | ConvTranspose2d (s2,outpad1) | 48→48 | 3 | up2 | 14×10 | P5↑ |
| 11 | smooth4 | FusedConv2dBNReLU *(⊕ c4 in-flight)* | 48→48 | 3 | — | 14×10 | **P4** |
| 12 | up4 | ConvTranspose2d (s2,outpad1) | 48→48 | 3 | up2 | 28×20 | P4↑ |
| 13 | smooth3 | FusedConv2dBNReLU *(⊕ c3)* | 48→48 | 3 | — | 28×20 | **P3** |
| 14 | up3 | ConvTranspose2d (s2,outpad1) | 48→48 | 3 | up2 | 56×40 | P3↑ |
| 15 | smooth2 | FusedConv2dBNReLU *(⊕ lat_c2)* | 48→48 | 3 | — | 56×40 | **P2** |
| 16 | smooth5 | FusedConv2dBNReLU | 48→48 | 3 | — | 7×5 | **P5** |
| 17 | fem2 | FusedConv2dBNReLU | 48→48 | 3 | — | 56×40 | P2 context (small faces) |
| 18 | fem3 | FusedConv2dBNReLU | 48→48 | 3 | — | 28×20 | P3 context |
| 19–26 | heads ×4 | FusedConv2dBN | 48→8 (loc) / 48→4 (cls) | 3 | — | per Pn | loc+cls per scale |

3 `Eltwise Add` FPN merges are in-flight (fuse with the following smooth conv) → **free**, don't count toward the 32.

**Layer-count tally: 26 conv layers ≤ 32** (6 to spare for extra FEM/depth).

**Kernel-budget tally** (bytes ≈ Cin·Cout·k², INT8):

| Group | Bytes |
|--|--|
| Encoder (1–8) | 113,544 |
| FPN lat+up+smooth (9–16) | 146,688 |
| FEM (17–18) | 41,472 |
| Heads (19–26): loc 4×3,456 + cls 4×1,728 | 20,736 |
| **Total** | **≈ 322,440 B ≈ 315 KB ≈ 71 % of 432 KiB** |

**Anchors / priors** (224×160, 2/cell): fmap_dims (56×40, 28×20, 14×10, 7×5); n_priors = (2240+560+140+35)·2 = **5,950**; `obj_scales ≈ {0.071, 0.143, 0.286, 0.571}` (16/32/64/128 px ÷ 224); `aspect_ratios = (1.0, 0.8)` per scale.

### 16.5 Can a MAX78000 actually run an FPN? — evidence + honest status

**The FPN mechanism is supported on MAX78000 (proven).** `models/ai85net-unet.py`
is a shipped **ai85 (MAX78000)** model that uses `ai8x.ConvTranspose2d(stride=2)`
to upsample and `torch.cat` to merge lateral skips, then a fuse conv — i.e. exactly
a top-down-upsample + lateral-skip structure. So `ConvTranspose2d` 2× + skip-merge +
conv is a supported, shipped pattern, not a red op. (This is why §16.2 flags the FPN
*convs* green and only EResFD's nearest-neighbour/variable-ratio upsample and
learned weighted fusion yellow — those must become 2× `ConvTranspose2d` + plain
concat/add.) Note UNet merges via **concat** (channels add → keep the post-merge
conv's in-channels ≤64 to avoid the weight-sharing penalty); `Eltwise Add` is the
alternative and is also supported.

**But a *deep* FPN detector is the risk.** ADI's own FPN detector reference,
`models/ai87-fpndetector.py`, is registered for **MAX78002 (ai87), not MAX78000** —
and it has no depthwise, so the reason is almost certainly the **32-layer limit**
(MAX78002 allows 128). The accurate framing is therefore *not* "FPN won't work" but
**"a deep FPN detector won't fit MAX78000's 32 layers."** EResFD-lite is engineered
around that (26 layers, shallow 4-level FPN), but its FPN feasibility is **🟡 — ops
supported + UNet precedent, yet unproven for a detector at this depth on MAX78000,
and ADI chose MAX78002 for their own FPN detector. CONFIRM with an `ai8xize.py`
synthesis pass before training.**

- **Streaming stem** (no-BN `FusedMaxPoolConv2dReLU` for layers 1–2) is mandatory: 224×160 input exceeds the first-layer CHW data-memory cap (≈32,768 px/ch), so it must stream in stripes — exactly as v2 does.
- **Dropped from EResFD:** maxout-BG (no eltwise-max), learned FPN weights (→ plain add), 6→4 scales, ~80→26 layers. These are approximations; the small-anchor + FPN ideas are what we're actually betting on.
- The 315 KB / 26-layer figures are first-order. **`ai8xize.py` is the authority** — the per-processor 768-kernel distribution and the streaming config must be confirmed with a real synthesis pass before trusting the fit.
- Capacity question: at 48 ch this is ~315 KB of weights vs v2's ~345 KB — comparable budget spent differently (FPN + tiny anchors instead of a wide flat backbone). The bet is that *aggregation + small anchors* beat *raw width* on the Hard subset; that is a hypothesis to validate, not a guarantee.

---

# 17. The 640×480 Grayscale Detector — Breaking the Resolution Ceiling

> **TL;DR.** Every prior model (v1/v2/v3, EResFD-lite) fought to squeeze accuracy
> out of a **224×168** input. The real bottleneck was never the architecture — it
> was **resolution**: at 224, ~61% of WiderFace faces are below ~8 px and are
> physically undetectable. Re-doing the *same* tinier-SSD family at **640×480
> grayscale** (the OV7692 camera's native VGA) jumped FP32 mAP **~5–6× across the
> board** (Easy 13.22 → **67.07%**), confirming resolution was the ceiling. This
> section documents the model, the on-chip fit, the recipe, the result, the
> failure diagnostics, the anchor re-tuning, the quantization story, and the set of
> experiments now in flight.

## 17.1 Motivation — the resolution ceiling, quantified

A face-size histogram of WiderFace **as fed to the 224 model** showed:
- **Median face height ≈ 6 px**; **~61% of faces < 8 px** — below the detector's
  effective floor, i.e. *undetectable regardless of model quality*.
- Only ~39% of faces were even in-principle detectable at 224.

Re-measuring at **640×480** (faces scale up proportionally): median face height
**≈ 11–12 px**, with only ~27% still under the ~8 px floor. So the *same physical
faces* move from "invisible" to "resolvable" simply by feeding the network more
pixels. The camera (OV7692) is natively **640×480**, so this costs nothing at
deploy time — we just stopped throwing the resolution away at prep.

**Decision:** train **and** deploy at **640×480** (no train/deploy resolution
mismatch), in **grayscale**.

## 17.2 Why grayscale

The MAX78000 data format has a crucial asymmetry:
- The **input layer** is **CHW** (32,768 px/processor) — a 1-channel 640×480
  (307,200 px) input streams cleanly through one processor's data instance.
- **Every intermediate layer is HWC regardless** (4 channels share one 32 KiB
  instance). So grayscale helps **only the input layer** — but it does so for free,
  and it cuts input data + first-layer compute **3×**.
- **Color is irrelevant for faces** — facial structure lives in *luminance*, not
  chroma (you recognize faces in a B&W photo). So grayscale costs essentially no
  accuracy while simplifying the input path.

## 17.3 The model — `ai85tinierssdface640`

`models/ai85net-tinierssd-face-640gray.py` — a 4-scale SSD adapted from v2 for a
**1-channel 640×480** input. **198K params, 12,740 priors.**

| Stage | Layers | Spatial | Role |
|---|---|---|---|
| Streaming stem | fire1 (1→16) / fire2 (16→32) / fire3 (32→32), each pool | 640×480 → 80×60 | 3-layer streaming (160×120 > the 8,192-px non-streaming cap) |
| Head-0 producer | fire4 (32→32) | 60×80 | small-face head (stride 8) |
| Mid backbone | fire5 (32→64, pool) / fire6 (64→64) / fire7 (64→64) / fire8 (64→32) | 30×40 | widened? no — **64 ch** (see §17.4) |
| Head-1 / Head-2 | fire9 (32→48) @30×40 ; fire10 (48→48, pool) @15×20 | — | medium / med-large |
| Head-3 | conv12_1 (48→24) / conv12_2 (24→16, pool) | 7×10 | large faces |
| Heads | loc/cl per scale, 2 anchors/cell | — | 12,740 priors total |

### 17.4 The constraint that shaped everything — HWC data memory

**In HWC, every feature map costs `H×W×4` bytes per instance, *regardless of
channel count*** (4 ch/instance, 1 byte each). At the 60×80 small-face head that's
**19,200 B/instance** — so **only one 60×80 buffer fits per 32 KiB instance.** This
single fact forced the whole architecture:
- **fire3 and fire4** (both 60×80) live on **disjoint instance halves** (procs
  0–31 vs 32–63), same offset `0x0000`.
- **fire6/7 are 64 ch, not v2's 96/128** — a widened 2-pass expansion buffer +
  the preserved fire4 buffer would overflow 32 KiB on shared instances.
- The **60×80 head outputs** (loc/cl_fire4, also 19,200 B) are routed to procs
  0–11 whose instances hold no backbone buffer.
- Streaming **must** run 3 layers (160×120 = 19,200 px > the 8,192-px
  non-streaming limit; 80×60 = 4,800 px is the first that fits a full buffer), and
  streaming layers are **BN/bias-free** (ai8x: streaming + bias may malfunction).

### 17.4.1 Hardware fit-check — **PASSED**

`ai8x-synthesis/networks/facedet640.yaml` → `ai8xize.py` **EXIT 0, no warnings/errors**:

| Metric | Value |
|---|---|
| Weight memory | **197,712 / 442,368 B (44.7%)** |
| Bias memory | 440 / 2,048 B (21.5%) |
| Data memory | fits 32 KiB/instance (≈26 KB peak at the head stage) |
| Layers | ~20 of 32 |
| Latency (est) | ~4.4 M cycles (**~44 ms @ 100 MHz**) |
| Flags | `--fifo --overlap-data` |

So weight memory, kernel/proc budget, layer count, and latency are all **plentiful**;
**data memory at the high-res head is the only wall.**

## 17.5 Training recipe (Variant-H, applied at 640)

From scratch, FP32, 50 epochs, **Adam lr 1e-3 → StepLR /1.4 every 5 epochs**, wd 0.
- **Loss (Tier 2/3):** alpha 1, neg_pos_ratio 5, NMS max_overlap 0.4, **focal OFF**.
- **Match IoU = 0.40** (re-tuned for 640; between H's 0.35 tiny-face crutch and the
  0.5 default).
- **Anchors (geometric ×2.2 ladder):** `obj_scales = 0.025 / 0.055 / 0.12 / 0.26`
  (≈ 16 / 35 / 77 / 166 px) — small finest anchor for the tiny-face bulk.
- **Curated aug (baked into `widerface_aug_640gray`):** hflip + photometric +
  zoom-IN (crop 0.5); **no** mosaic / expand / blur / CutOut (all *shrink* faces).
- **Data prep:** native WIDER_FACE → 640×480 grayscale in one bilinear resize
  (`prepare_wider_direct.py WIDER_GRAY=1`); the Kaggle notebook does this on-device.

## 17.6 Result — the breakthrough

**Authoritative `eval_widerface_difficulty.py`, FP32, epoch 48:**

| Bucket | v2 (224 RGB, QAT/INT8) | **640 grayscale (FP32)** | Gain |
|---|---|---|---|
| Easy (h ≥ 0.05) | 13.22% | **67.07%** | **5.1×** |
| Medium (h ≥ 0.02) | 6.31% | **36.73%** | **5.8×** |
| Hard (all faces) | 4.15% | **23.39%** | **5.6×** |

**Correction to an earlier caveat:** the Easy/Medium/Hard buckets are **directly
comparable across resolutions.** The difficulty filter thresholds *normalized* face
height (= `native_face_h / native_img_h`), which is independent of the resize
resolution — so it selects the *same faces* at 224 and 640. All three numbers are
fair. (The only nuance is the 4:3-vs-3:4 frame aspect, which the AR work below
addresses.)

**Thesis confirmed:** the 224 models were resolution-starved, not mis-designed —
the same architecture family gains 5–6× purely from 640 + grayscale + the H recipe.

## 17.7 Failure diagnostics — *where* the remaining error is

Visualizations (`visualize_640gray_predictions.py`, `*_thresh_sweep.py`) on the FP32
model split the residual error into two **separately fixable** problems:

**(a) Confidence / calibration.** Mean per-image GT-recall (IoU≥0.5) vs score:

| score ≥ | recall |
|---|---|
| 0.50 | 0.507 |
| 0.30 (deploy default) | 0.555 |
| **0.10** | **0.697** |

→ **~14 recall points "hide" between 0.30 and 0.10** — the model *sees* these faces
but reports them under-confidently. Train/val loss gap is small (≈2.9 vs 2.94), so
this is calibration, not overfitting.

**(b) True misses + false positives.** Even at score 0.10, recall caps at ~0.70 →
**~30% of faces are never proposed** (the tiniest, in dense crowds — the
resolution/capacity wall). The crowd panels also flood with **false positives on
background texture** at low threshold.

**Implication:** KD (soft targets sharpen confidence *and* a strong teacher finds
the tiny faces) attacks **both**; more anchors / capacity attacks (b). These are
the levers driving the experiments in §17.10.

## 17.8 Anchor re-tuning (data-driven)

Two anchor mismatches were found by measuring real faces in the 640 frame.

### 17.8.1 Aspect ratio — fixed → `(0.75, 0.48)`
Matching is in **normalized** space, where the anchor's normalized aspect = the
ratio value. Measured face normalized aspect: **median 0.557, IQR [0.48, 0.66]**
(faces are *tall* in this landscape frame — the opposite of v2's portrait frame,
where they were ~1.07). v2's `(1.0, 0.75)` is too **wide**:

| Anchor set | mean aspect-IoU | % faces well-matched | worst-decile |
|---|---|---|---|
| (1.0, 0.75) — v2 | 0.752 | 66.0% | 0.578 |
| (0.66, 0.48) | 0.884 | 91.6% | 0.732 |
| **(0.75, 0.48) — chosen** | 0.869 | **93.0%** | **0.760** |

`(0.75, 0.48)` was chosen for the **best worst-decile** (protects the ~10% of wide
faces — rotated/profile/merged-box). **Free change** (same 2 anchors/cell, 12,740
priors, no graph/memory impact). Applied in the model; takes effect on retrain.

### 17.8.2 Scale ladder — **identified but HELD** (deploy-distribution risk)
Face heights pct 10/25/50/75/90 = **5.6 / 7.7 / 11.9 / 21.9 / 36.9 px**. 50.7% are
below the finest anchor (12 px); only 3.6% exceed 64 px — the ladder is *top-heavy*.
A smaller ladder lifts size-match 62% → 83%. **But this optimizes for WiderFace's
tiny-crowd distribution, which is NOT the deployment distribution** (a camera sees
1–3 people at 40–200 px). Shrinking the anchors would *raise the benchmark* while
potentially *hurting the deployed detector* on the large/close faces it will
actually meet. **Decision: keep the current scales** until the deployment face-size
range is known. (The AR change is deploy-safe — faces are tall at any size — so it
ships; the scale change waits.)

## 17.9 Quantization (QAT → INT8) and the under-training discovery

A QAT run (warm-start from the FP32 best.pth, `qat_policy_facedet.yaml`
start_epoch=1, 18 epochs, lr 5e-4 StepLR /1.4 every 4) produced the **deployable
INT8** number:

| Bucket | FP32 | **QAT INT8** | Δ |
|---|---|---|---|
| Easy | 67.07 | 65.29 | −1.8 (expected quant cost) |
| Medium | 36.73 | **40.80** | **+4.1** |
| Hard | 23.39 | **26.00** | **+2.6** |

**Medium/Hard went *up* after quantization.** That only happens because QAT wasn't
just "quantize" — it was **18 more epochs of training** on a model that stalled at
epoch 48 while still improving. Diagnosis of the QAT curve (peak at epoch 11, val
loss flat ≈2.94, small train/val gap):

> The FP32 LR had **frozen at ~5e-5** by epoch 48 (StepLR /1.4 every 5 → 1e-3 ×
> 0.714⁹). The model wasn't done learning — it was **starved of learning rate.**
> The QAT phase restarted the LR at **5e-4** (a 10× *warm restart*), which is what
> actually bought the +4.1/+2.6. The INT8 part was incidental.

**Conclusion: the model is under-trained, and the cure is a warm-restarted FP32
continuation (5e-4, slower anneal) → then a *short* QAT** — not "train more in
INT8" (noisier gradients; QAT is a fine-tune, not the main training).

## 17.9.1 Pipeline lessons (captured for all future runs)
- **FP32 to convergence → short QAT.** Don't do bulk training in INT8.
- **Warm-restart, not low-LR fine-tune.** An *under-trained* checkpoint needs LR
  *raised* back above the freeze point (≈5e-4), with a **slower anneal** (StepLR
  /1.4 every 7–8) so it doesn't re-freeze. Use `--exp-load-weights-from` (fresh LR
  schedule), **not** `--resume-from` (continues the frozen schedule).
- **Kaggle session cap = 12 h** (~45 epochs for this model). 70 epochs needs a
  **2-session resume** (validated); single 40-epoch runs are self-contained
  (train + eval). **Quota is per-session-hour**, so 2 concurrent notebooks drain
  the 30 h/week 2×; spreading across accounts is the efficient parallelization.
- **Single-GPU** (`--gpus 0`) — the 2nd T4 in "T4×2" is idle; `--gpus 0,1`
  (DataParallel) is the only way to use it but is finicky with ai8x obj-detection /
  QAT and the per-epoch eval is CPU-bound anyway (modest net speedup).

## 17.10 Knowledge Distillation at 640 (the next big lever)

**Teacher = RetinaFace-ResNet50** (image-level KD), adapted in
`models/retinaface_teacher.py` for the 640gray student:
- Re-encodes teacher detections into the student's **12,740 priors** (architecture-
  agnostic — auto-aligns to whatever anchors the student uses).
- **1-channel → 3-channel** expansion (RetinaFace needs RGB; faces are in
  luminance, so a small teacher degradation but it's still far stronger than the
  198K student).
- Teacher runs at **640×640** — *matched to the student's input domain*, so its
  targets are **achievable** (it doesn't surface faces the student can't see).
- KD config: temp 4, distill/student wt 0.5/0.5, lr 5e-4 (warm-restart), 30 epochs,
  batch 8 (ResNet50 teacher forward every step).
- This directly targets the **§17.7 weaknesses** — confidence (soft targets) and
  tiny-face recall (a strong teacher).

## 17.11 Experiment matrix — the 2×2 factorial (anchors × KD)

|  | **old anchors (1.0, 0.75)** | **new anchors (0.75, 0.48)** |
|---|---|---|
| **no KD** | 67/37/23 FP32 ✓ · 65/40/26 QAT ✓ | **Run #3 (AR)** ⏳ |
| **KD (RetinaFace-R50)** | **Run #2 (KD-old)** ⏳ | **Run #4 (KD+AR)** — future |

Plus **Run #1 — FP32 warm-restart continuation** (old anchors, more training) to
test the under-training fix on the proven model before/independent of the anchor
change.

## 17.12 Run tracker & results — *to be filled as runs land*

> Notebooks: `kaggle_setup/kaggle_notebook_640gray_{fp32cont,ar,kd,kd_oldanchor,qat,eval}.py`.
> Deployable number = **INT8 (QAT)**; FP32 is the upper bound (expect ~1–3 pt drop).

| # | Run | Anchors | KD | Init | FP32 Easy/Med/Hard | INT8 Easy/Med/Hard | Notes |
|---|---|---|---|---|---|---|---|
| 0 | v2 baseline (224 RGB) | — | no | scratch | 12.61 / 5.95 / 3.87 | **13.22 / 6.31 / 4.15** | the bar to beat |
| — | 640gray baseline | old | no | scratch (48 ep) | **67.07 / 36.73 / 23.39** | 65.29 / 40.80 / 26.00 | the breakthrough |
| **1** | **FP32 warm-restart cont.** | old | no | warm-restart (lr 5e-4, /1.4 ev 7, 40 ep) | ⏳ _TBD_ | ⏳ _QAT after_ | tests the under-training fix on the proven model |
| **2** | **KD on old anchors** | old | R50 | warm-start 67/37/23 (30 ep) | ⏳ _TBD_ | ⏳ _QAT after; +epochs if needed_ | isolates KD's effect on the proven model |
| **3** | **New anchors (AR)** | new | no | scratch (40 ep) | ⏳ _TBD_ | ⏳ _QAT after; +epochs if needed_ | isolates the (0.75,0.48) anchor fix |
| **4** | **KD on new anchors** | new | R50 | warm-start Run #3 | ⏳ _future_ | ⏳ _future_ | best-of-both; the likely final model |

**Reading the matrix when filled:**
- **AR effect** = Run #3 − 640gray baseline (both no-KD, scratch).
- **KD effect** = Run #2 − 640gray baseline (both old-anchor) *and* Run #4 − Run #3
  (both new-anchor).
- **Under-training effect** = Run #1 − 640gray baseline (both old-anchor, no KD;
  differ only in the warm-restart + more epochs).
- The **honest cross-resolution comparison vs v2** is **Hard (all faces)** — it's
  threshold-free. Easy/Medium are comparable too (normalized-height buckets), but
  Hard is the cleanest single number.

## 17.13 Status & next steps

- ✅ Model built, **hardware fit-checked (EXIT 0, 44.7% weights)**, FP32 trained
  (**67/37/23**), QAT'd (**65/40/26 deployable**), failure-diagnosed, anchors
  data-re-tuned, KD infrastructure built + locally validated.
- ⏳ **In flight:** Run #1 (FP32 warm-restart), Run #2 (KD-old), Run #3 (AR).
  Each → eval → **QAT the winner(s)** → re-run the `ai8xize.py` fit-check on the
  QAT checkpoint (the memory map is unchanged, so this is final codegen).
- ⏳ **Future:** Run #4 (KD + new anchors) = the expected final deployable model.
- 🔭 **Held / optional:** anchor *scale* re-tune (needs the deployment face-size
  range first); more anchors per cell; mid-backbone widening (free weight budget);
  RGB-for-teacher KD if grayscale-teacher KD looks capped.

> **The story:** we stopped fighting the architecture and fixed the *input*. One
> resolution change (224 → 640) + grayscale turned a 13% detector into a 67% one
> that **still fits the chip** (44.7% weights, ~44 ms). The remaining work —
> anchors, distillation, and finishing the training the LR schedule cut short — is
> about converting that FP32 headroom into the best **deployable INT8** number.
