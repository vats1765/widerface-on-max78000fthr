# EResFD-lite32 — train + eval on Kaggle

`ai85eresfdlite32` is the 32-channel, FPN, standard-conv face detector that
**ai8xize.py confirmed synthesizes cleanly on MAX78000** (busiest proc ~300/768,
data mem 0x7b00/0x8000, 31 layers). This trains it on WiderFace to find out if a
~160K-param model can beat v2's 13.2%.

## IMPORTANT prerequisites
- **Rebuild + re-upload the bundle.** This run needs files that changed locally:
  `models/ai85net-eresfd-lite32.py` (new), `datasets/widerface.py` (added the
  224x160 `widerface_160`/`widerface_aug_160` variants), and
  `eval_widerface_difficulty.py` (added the `eresfd32` branch). Re-run
  `kaggle_setup/prepare_upload.sh` and upload the fresh `ai8x_kaggle_bundle.tar.gz`.
- **Input is 224x160, NOT 224x168.** The model's FPN needs W=160 for clean 2x
  upsampling, so it MUST be trained with `--dataset widerface_aug_160` (the new
  224x160 loader). Using the 168-wide dataset would produce W=42 feature maps and
  a prior-count mismatch (crash). The eval script auto-selects 224x160 for
  `--model eresfd32`.
- **Kaggle account:** running under **vatsalpro**. Upload the bundle dataset under
  that account and set `DATASET_SLUG` in `kaggle_notebook.py` to the vatsalpro
  slug. No warm-start/teacher dataset is needed (this trains from scratch), so the
  bundle dataset is the only attachment required.

## Stage 1 — train (FP32 0-49 + QAT 50-99 -> deployable)
```
python train.py \
  --deterministic --print-freq 50 \
  --epochs 100 \
  --optimizer Adam --lr 1e-3 --wd 5e-4 \
  --compress policies/cosine_lr_scratch.yaml \
  --model ai85eresfdlite32 --use-bias \
  --dataset widerface_aug_160 --data <DATA_DIR> \
  --device MAX78000 --obj-detection \
  --obj-detection-params parameters/obj_detection_params_facedet_rebaseline.yaml \
  --batch-size 64 \
  --qat-policy policies/qat_policy_facedet_scratch.yaml \
  --validation-split 0.1 --compiler-mode none \
  --out-dir /kaggle/working/logs
```
Notes:
- Same proven recipe as v2's 13.2% run (Adam, lr 1e-3 cosine, wd 5e-4, mosaic aug
  via `widerface_aug_160`, **plain CE** via the rebaseline params — focal stays OFF,
  its code path is buggy). FP32 epochs 0-49 then QAT 50-99 -> a deployable INT8 model.
- **No `--head-lr-mult`**: this model's heads (`loc_p2`/`cl_p2`...) are top-level
  modules, NOT under `self.pred_convs`, so the `--head-lr-mult` partition (matches
  the substring `pred_convs.`) would silently no-op (single group + warning). Omitted
  for clarity. If differential head LR is wanted later, nest the heads under a
  `self.pred_convs` module so the partition picks them up.
- From scratch (no warm-start — new architecture, no transferable v2 weights).
- Output: `qat_best.pth.tar`.

## Stage 2 — authoritative eval
```
python eval_widerface_difficulty.py \
  --checkpoint <qat_best.pth.tar> --model eresfd32 \
  --device MAX78000 --nms-score 0.05 --label eresfd32_qat
```
(NO `--no-qat` for a QAT checkpoint.) Auto-uses the 224x160 val set. Compare the
Easy/Medium/Hard line to v2's **13.20 / 6.30 / 4.12**.

## What success looks like
- Beats v2 on Hard especially (the small-anchor obj_scales 0.071/0.143/0.286/0.571
  target tiny faces) -> validates the EResFD narrow-standard-conv-FPN bet.
- Roughly matches v2 -> the FPN aggregation compensates for the smaller capacity;
  worth iterating (e.g. mixed 32/48 banks, extra FEM).
- Well below v2 -> 160K/32ch is too small; the macro idea is sound but needs more
  capacity than the MAX78000 per-processor weight budget comfortably allows.
```
```
