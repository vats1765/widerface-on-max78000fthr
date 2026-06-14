# High-Res Prep Experiment — Run Configs

**Question under test:** does prepping WiderFace by resizing native → **224×168
directly** (instead of the lossy native → 128×128 → 224×168 two-step) improve
v2's mAP? The model input is unchanged at `(3, 224, 168)`; only image fidelity
differs — small faces are ~2.6–4.3× sharper (see `prep_fidelity_comparison.png`).

## Pipeline (what was built)

| Step | Artifact | What it does |
|---|---|---|
| 1. Re-prep | `ai8x-training/prepare_wider_direct.py` | native WIDER_FACE → **168×224 (W×H)** in one bilinear resize → `datasets/widerface_224` (non-destructive; old 128px set untouched) |
| 2. Bundle | `kaggle_setup/prepare_upload_224.sh` | stages `widerface_224` **as** `datasets/widerface` → `/tmp/ai8x_kaggle_bundle_224.tar.gz` (no Kaggle-side loader change) |
| 3. Train | `kaggle_setup/kaggle_notebook_highres.py` | v2 from scratch, FP32, v2's exact recipe, on the 224 data |

## Step 1 — Re-prep (local, ~done)

```bash
cd ai8x-training
python3 prepare_wider_direct.py            # writes datasets/widerface_224/
# Output: 12876 train + 3222 val at 168x224 (W x H), ~394 MB
```
Config via env vars: `WIDER_IMG_W` / `WIDER_IMG_H` (default 168/224),
`WIDER_OUT`, `WIDER_NATIVE_ROOT`, `WIDER_LIMIT` (smoke test).

## Step 2 — Bundle (local, ~done)

```bash
sh kaggle_setup/prepare_upload_224.sh      # writes /tmp/ai8x_kaggle_bundle_224.tar.gz (~319 MB)
```

## Step 3 — Upload + train (Kaggle)

1. Upload `/tmp/ai8x_kaggle_bundle_224.tar.gz` as a **new** Kaggle Dataset
   (suggested slug `widerface-on-max-224`).
2. In `kaggle_notebook_highres.py` set `DATASET_SLUG` to that slug.
3. Notebook settings: Accelerator = GPU T4 ×2, Internet = ON. Attach the dataset.
4. Run. It trains, then runs the **authoritative** `eval_widerface_difficulty.py`
   automatically and prints Easy/Medium/Hard mAP into the log.

### Recipe (already set in the notebook)

| Knob | Value | Note |
|---|---|---|
| model | `ai85tinierssdfacev2` | same arch as the 12.61% baseline |
| dataset | `widerface_aug` | mosaic 0.5, v2's winning recipe |
| init | from scratch (`WARMSTART_CKPT_NAME=None`) | clean comparison, not a fine-tune |
| epochs | 50, FP32 only (`--qat-policy None`) | v2's FP32 best was epoch 44 on this curve |
| lr | 1e-3 cosine (`cosine_lr_scratch.yaml`) | T_max=100, head-lr-mult 3.33, wd 5e-4 |
| loss | plain CE (`obj_detection_params_facedet_rebaseline.yaml`, focal_gamma=0) | like v2 |
| batch | 64 | |

**The ONLY changed variable vs the documented run is the dataset resolution.**

## Reading the result

| Run | Easy mAP (FP32) | Verdict |
|---|---|---|
| **Control** (v2 on 128px data) | **12.61%** | documented baseline (no run needed) |
| This run (v2 on 224-direct data) | _measure_ | **> 12.61% ⇒ prep helps** |

(Control after QAT was 13.22%; QAT here is a separate follow-up once the FP32
delta is confirmed positive.)

## Follow-ups (only if FP32 delta is positive)

1. **Add QAT** — re-run with `--qat-policy qat_policy_facedet_scratch.yaml`,
   epochs 100 (0–49 FP32 + 50–99 QAT). Compare to 13.22%.
2. **Store larger for aug headroom** — re-prep at e.g. 256×256 (`WIDER_IMG_W=256
   WIDER_IMG_H=256`) so SSD random-crop/expand sample real detail before the
   final downscale to 224×168. Bigger gain, bigger bundle.
3. **Aspect ratio / bigger input** — see the model-side notes; changing the input
   shape means re-deriving `fmap_dims`, `obj_scales`, and the anchors, plus an
   `ai8xize.py` memory re-check.
