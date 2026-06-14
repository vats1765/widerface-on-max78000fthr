# Variant H + KD run guide (`kaggle_notebook_highres_H_KD.py`)

Distills a **RetinaFace** teacher into the **v2/H** student. Separate notebook —
does NOT touch `kaggle_notebook_highres_H_anchor.py`. Goal: measure what KD adds
on top of the full H recipe (small-anchor 0.06 + match-IoU 0.35 + curated aug,
v2 from scratch, FP32, 50 ep).

## How the teacher works (image-level KD)
`models/retinaface_teacher.py` (adapted v1→v2) wraps biubug6 RetinaFace:
forward @640² → decode → NMS → **re-encode detections into the student's prior
space**. It builds the student priors by importing the v2 model's
`create_prior_boxes()`, so it **auto-aligns with H's small-anchor 0.06** layout.
Output is `(B,6230,4)` locs + `(B,6230,2)` cls — identical to v2, so the
element-wise `ObjectDetectionKDPolicy` loss (`SmoothL1(loc)+KL(cls)·T²`) applies
directly. Teacher is **training-time only**, never quantized/deployed.

Registered factories: `retinaface_resnet50_v2` (strong, default) and
`retinaface_mbnet025_v2` (lighter fallback).

## Weight loading (important)
The teacher self-loads its weights from the **`RETINAFACE_WEIGHTS`** env var in
`__init__`. We do NOT use `--kd-resume`: distiller's `load_lean_checkpoint` runs a
name+shape match against `model.state_dict()` (keys prefixed `teacher.`) which
matches **zero** bare RetinaFace keys → teacher would stay random. The notebook
discovers the weights file and exports the env var to the train subprocess.

## One-time prep
1. **Rebuild + re-upload the 224 bundle** so it includes the KD files:
   ```
   bash kaggle_setup/prepare_upload_224.sh      # → /tmp/ai8x_kaggle_bundle_kd.tar.gz
   ```
   Now bundles: `models/retinaface/`, adapted `models/retinaface_teacher.py`,
   `utils/kd_objectdetection.py`, and `pretrained/retinaface_mbnet025.pth`
   (mobile fallback, zero-setup). Upload as dataset `widerface-on-max-kd`.
2. **ResNet50 teacher weights** (default backbone): get biubug6
   `Resnet50_Final.pth` (~110MB) and either
   - upload it as a small Kaggle dataset and attach it (auto-discovered), or
   - set `TEACHER_GDOWN_ID` in the notebook to its Google-Drive file id.
   (Skip this if you set `TEACHER_BACKBONE="mobile0.25"` — that one is bundled.)

## Run
- Notebook Settings: GPU T4 ×2, Internet ON.
- Attach: the rebuilt `widerface-on-max-kd` + (for resnet50) the weights dataset.
- Top of notebook: `DATASET_SLUG`, `TEACHER_BACKBONE` (`resnet50`|`mobile0.25`),
  `KD_TEMP=4`, `KD_DISTILL_WT=KD_STUDENT_WT=0.5`.
- batch-size is **32** (down from H's 64) — the resnet50 teacher runs a 640²
  forward every batch; halving keeps T4 memory in budget. Bump back toward 64 for
  mobile0.25 if memory allows.
- Eval tail runs `eval_widerface_difficulty.py --model v2 --no-qat` on the FP32
  `best.pth.tar`. **Compare to H's FP32 Easy mAP** (the only changed var is KD).

## Notes / follow-ups
- This run is **FP32-only** (mirrors H). If KD beats H, add QAT 50–99 for a
  deployable `qat_best` (mirror the v2 13.2% recipe; teacher stays FP32).
- GATE: if KD ≤ H, the teacher/temperature/weights need revisiting before QAT.
- Sanity in the log: `[RetinaFaceTeacher] loaded N/N <backbone> teacher tensors`
  must show a non-zero load, else the teacher is random (KD meaningless).
