# KD pipeline run configs (bigger-sibling teacher → v2 student)

Two Kaggle runs. **Stage 1** trains the wide+deep teacher (FP32, training-only —
never deployed, so no MAX78000 budget limit). **Stage 2** distills it into the
deployable v2 student (with QAT) via `ObjectDetectionKDPolicy`.

Both reuse `parameters/obj_detection_params_facedet_rebaseline.yaml` (**focal OFF /
plain CE** — v2's 13.2% recipe; the focal path in multiboxloss.py is buggy, do not
re-enable). Teacher (`ai85tinierssdfaceteacher`, 3.12M params) and student
(`ai85tinierssdfacev2`) share an identical 6230-prior output layout — verified by
instantiating both and checking `priors_cxcy` allclose + matching forward shapes.

---

## Stage 1 — train the teacher (FP32 only)

```
python train.py \
  --deterministic --print-freq 50 \
  --epochs 100 \
  --optimizer Adam --lr 1e-3 --head-lr-mult 3.33 --wd 5e-4 \
  --compress policies/cosine_lr_scratch.yaml \
  --model ai85tinierssdfaceteacher --use-bias \
  --dataset widerface_aug --data <DATA_DIR> \
  --device MAX78000 --obj-detection \
  --obj-detection-params parameters/obj_detection_params_facedet_rebaseline.yaml \
  --batch-size 32 \
  --qat-policy None \
  --validation-split 0.1 --compiler-mode none \
  --out-dir /kaggle/working/logs
```
Notes:
- `--qat-policy None` → **FP32 ONLY. The teacher is never quantized** (no QAT, no
  INT8 fake-quant) — weights stay float32 the whole run. It is training-time-only
  and never synthesized to the chip, so full precision maximizes its quality
  (= the student's ceiling). Do NOT add a QAT policy or `--act-mode-8bit` here.
- `--batch-size 32` (teacher is 8.5× v2; bump to 64 if T4 memory allows).
- Same aug (mosaic) + plain CE that produced v2's 13.2% — teacher should clear
  13.2% comfortably; that headroom is the student's ceiling. GATE: if the teacher
  does NOT beat v2, KD is pointless — re-check before Stage 2.
- Eval teacher with the authoritative pipeline: `eval_widerface_difficulty.py`
  only knows v1/v2/v3, so EITHER add a `teacher` branch there OR read the
  (now-fixed) in-train mAP as a directional gate. Output: teacher `best.pth.tar`.
- Download teacher `best.pth.tar` → upload as a Kaggle Dataset (e.g.
  `vatsaldixit/widerface-teacher-best`) to feed Stage 2.

## Stage 2 — distill teacher → v2 student (FP32 0-49 + QAT 50-99, deployable)

```
python train.py \
  --deterministic --print-freq 50 \
  --epochs 100 \
  --optimizer Adam --lr 1e-3 --head-lr-mult 3.33 --wd 5e-4 \
  --compress policies/cosine_lr_scratch.yaml \
  --model ai85tinierssdfacev2 --use-bias \
  --dataset widerface_aug --data <DATA_DIR> \
  --device MAX78000 --obj-detection \
  --obj-detection-params parameters/obj_detection_params_facedet_rebaseline.yaml \
  --batch-size 64 \
  --qat-policy policies/qat_policy_facedet_scratch.yaml \
  --validation-split 0.1 --compiler-mode none \
  --out-dir /kaggle/working/logs \
  --kd-teacher ai85tinierssdfaceteacher \
  --kd-resume <TEACHER_BEST_CKPT.pth.tar> \
  --kd-temp 4 --kd-distill-wt 0.5 --kd-student-wt 0.5 --kd-teacher-wt 0 \
  --kd-start-epoch 0
```
Notes:
- Student trains from scratch WITH KD (mirrors how v2's 13.2% was made, + the
  teacher signal). Optional accelerator: warm-start the student from v2's FP32
  best via `--exp-load-weights-from <v2_fp32_best>` (NOT the QAT ckpt — its BN is
  folded and won't match the FP32 student's separate BN). Don't combine
  `--exp-load-weights-from` with `--kd-resume` confusion: `--kd-resume` loads the
  TEACHER; `--exp-load-weights-from` loads the STUDENT.
- KD loss = `0.5*GT_MultiBoxLoss + 0.5*(SmoothL1(s_loc,t_loc) + KL(s_cls,t_cls)·T²/n_priors)`.
- Teacher stays FP32 while the student enters QAT at epoch 50 — the policy passes
  `act_mode_8bit` so the /128 scaling is handled. Output: student `qat_best.pth.tar`.
- Validate the final student with the authoritative QAT eval (the one that
  confirmed 13.2%): `eval_widerface_difficulty.py --model v2` (NO --no-qat).

## Notebook wiring
Each stage = swap the `training_args` block in `kaggle_notebook.py`. Stage 2 also
needs a teacher-checkpoint discovery step (mirror the existing warm-start
discovery: os.walk /kaggle/input for the teacher dataset, set `--kd-resume`).
