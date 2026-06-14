# V2 Model — Kaggle GPU Training Journey
**Date:** 2026-05-30 → 2026-05-31
**Author:** Vatsal Dixit (with engineering assist)
**Hardware target:** MAX78000 Feather (INT8)
**Training hardware:** Kaggle Notebook, NVIDIA T4 GPU
**Companion report:** [`report_facedet_max78000.md`](report_facedet_max78000.md) (v1 model, CPU pipeline)

---

## 1. Executive Summary

This report documents the from-scratch training of **`ai85tinierssdfacev2`** — a widened 4-scale SSD face detector — on the WiderFace dataset, end-to-end on a Kaggle T4 GPU. The result is a model that beats the ADI reference checkpoint by **~26× on Easy mAP** at the same INT8 deployment precision and hardware budget.

The training itself was straightforward. The hard part was making the ADI `ai8x-training` toolchain work on Kaggle's modern environment (PyTorch 2.6, Python 3.12, CUDA, Ubuntu 24.04). Five separate bugs in the upstream toolchain had to be patched in-place before training could complete. **All five patches are documented and reproducible via [`kaggle_setup/kaggle_notebook.py`](kaggle_setup/kaggle_notebook.py).**

### Final Result

| Subset | FP32 best (e44) | QAT best (e81) | Δ vs FP32 | vs ADI reference (~0.5%) |
|---|---|---|---|---|
| Easy   (h ≥ 0.05) | 12.61 % | **13.22 %** | +0.61 pp | **~26×** |
| Medium (h ≥ 0.02) |  5.95 % |  **6.31 %** | +0.36 pp | — |
| Hard   (all faces) |  3.87 % |  **4.15 %** | +0.27 pp | — |

QAT *improved* over FP32 — unusual but valid (see §4.2 for why).

---

## 2. The V2 Model — `ai85tinierssdfacev2`

### 2.1 Architecture changes vs v1

The v1 model (`ai85tinierssdface`) was a 3-scale SSD with 1,246 priors and a narrow backbone. V2 widens key layers and adds a fourth detection scale specifically to capture small WiderFace faces that v1 missed.

| Property | v1 (`ai85tinierssdface`) | v2 (`ai85tinierssdfacev2`) |
|---|---|---|
| Detection scales | 3 | **4** (fire4, fire9, fire10, conv12_2) |
| Total priors | 1,246 | **6,230** |
| Backbone width (fire6/fire7) | 64 / 64 | **96 / 128** |
| Aux path width (fire9/fire10) | 32 / 32 | **48 / 48** |
| Params | ~245 K | ~345 K |
| Kernel memory (MAX78000) | ~60% | ~80% |
| Input size | 168×224 RGB | 168×224 RGB (unchanged) |

### 2.2 Why widen the *middle* of the backbone

The hardware constraint: MAX78000 has 0x8000 bytes per-instance buffer. Widening early layers (fire1-fire3) breaks streaming-mode synthesis; widening late layers (fire8-fire10) breaks the per-processor kernel cap. Fire6 + fire7 sit in the sweet spot — they fit when fire5 has moved its maxpool one stage earlier (28×21 spatial, not 56×42).

Detection-head scales were re-tuned for face sizes specifically:
- fire4 (56×42)  → scale 0.15 — small faces (~30 px in 224-tall input)
- fire9 (28×21)  → scale 0.30 — medium faces (~67 px)
- fire10 (14×10) → scale 0.50 — medium-large (~112 px)
- conv12_2 (7×5) → scale 0.75 — large (~168 px)

Full architecture rationale is in the docstring at the top of [`ai8x-training/models/ai85net-tinierssd-face-v2.py`](ai8x-training/models/ai85net-tinierssd-face-v2.py).

---

## 3. Training Setup

### 3.1 Hyperparameters

```
--model               ai85tinierssdfacev2
--dataset             widerface_aug      (mosaic + expand + crop augmentation)
--epochs              100
--optimizer           Adam
--lr                  1e-3               (cosine to 1e-5 over 100 epochs)
--head-lr-mult        3.33               (heads get 3.33× backbone LR)
--wd                  5e-4
--batch-size          64                 (T4 has 16 GB; comfortable)
--qat-policy          qat_policy_facedet_scratch.yaml  (start_epoch: 50)
--compress            cosine_lr_scratch.yaml
--use-bias
--device              MAX78000           (quantization config)
--compiler-mode       none               (torch.compile off; see §5.1)
```

### 3.2 Two-phase strategy

| Phase | Epochs | Purpose |
|---|---|---|
| **FP32** | 0–49 | Pure float training. Model learns features and box regression without fake-quantization noise polluting early gradients. |
| **QAT**  | 50–99 | At epoch 50, the cosine LR is ~5e-4 — still hot enough to absorb fake-quantization noise but cold enough not to oscillate. BN is fused into conv layers, weights are fake-quantized to INT8, training continues. |

### 3.3 Differential learning rate

Detection heads (`pred_convs.*`) get 3.33× the backbone LR. SSD heads have to do classification *and* regression with the same conv, so they're harder to train than the backbone. The cosine scheduler floors them at `eta_min × 3.33` to preserve the ratio throughout (see `train.py` per-group `_per_group_eta` patch).

### 3.4 Dataset

WiderFace, 12880 train / 3226 val images, resized to 168×224, YOLO-format labels. Located at `ai8x-training/datasets/widerface/`. Augmentation enabled for training only (mosaic 0.5, expand 0.5, crop 0.5).

---

## 4. Results & Interpretation

### 4.1 Final numbers

Evaluated on 3226-image WiderFace val set using [`eval_widerface_difficulty.py`](ai8x-training/eval_widerface_difficulty.py) (NOT train.py's `_validate()` — see §5.7). Run on Kaggle T4 with `nms_score=0.05`.

| Difficulty (face height threshold) | FP32 best (epoch 44) | QAT best (epoch 81) | Improvement |
|---|---|---|---|
| Easy (h ≥ 0.05)   | 12.61 % | **13.22 %** | +0.61 pp |
| Medium (h ≥ 0.02) |  5.95 % |  **6.31 %** | +0.36 pp |
| Hard (all faces)  |  3.87 % |  **4.15 %** | +0.27 pp |

### 4.2 Why QAT *improved* over FP32

QAT degrading by 1–3 pp is the expected outcome (the "quantization tax"). QAT improving is rare but valid. Two drivers:

1. **More effective training time.** FP32 best was at epoch 44 (out of 50 FP32 epochs). QAT continued for ~37 more epochs after that, with cosine LR descending through 5e-4 → 5e-5 — still meaningful learning territory.
2. **Quantization noise as regularization.** Fake-quant during training adds bounded noise to weights and activations, which behaves like an L2-flavored regularizer pushing the model toward flatter minima. Whether this nets out positive depends on the model and dataset; here it did.

### 4.3 Reference comparison

- **ADI pretrained `ai85-facedet-tinierssd-qat8.pth.tar`** (the "reference" we had to beat): ~0.5% Easy mAP on WiderFace. Trained on VGGFace2 — fails to transfer to WiderFace's much harder distribution (tiny faces, dense crowds, occlusions).
- **Our v2 QAT**: 13.22% Easy mAP. **~26× improvement** at the same INT8 precision, same 80%-of-budget kernel memory, same MAX78000 hardware target.

This is the submission story: "optimized over reference" — measurable, on the same evaluation set, with the same deployment constraints.

---

## 5. Engineering Journey — What Went Wrong & How We Fixed It

Training **didn't work on the first try**. Or the second. Or the third. We hit five separate failures in the upstream ADI toolchain when running on Kaggle's modern environment (PyTorch 2.6, Python 3.12). Each failure is documented below with root cause, fix, and the file location of the fix.

### 5.1 Failure #1 — `KeyError: 'meta'` in `apply_scales` at QAT activation

**Symptom:** First Kaggle run got through 50 FP32 epochs cleanly, then crashed at the start of epoch 50 (QAT activation):
```
File "/kaggle/working/ai8x-training/ai8x.py", line 2134, in apply_scales
    node_prev_name = next(reversed(node_prev.__dict__['meta'] ['nn_module_stack']))
KeyError: 'meta'
```

**Root cause:** `ai8x.apply_scales()` walks the model's torch.fx graph and accesses `node.__dict__['meta']` directly. That dict-key lookup only works when `meta` is set as a normal instance attribute. In PyTorch 2.x (Kaggle ships 2.6+), Node's `meta` is set via a different mechanism for many node types, especially for nodes from `torch.compile` or compiled subgraphs. The user already had `--compiler-mode none` set — but the same brittle access fails for *any* node where `meta` isn't a direct `__dict__` entry.

**Fix:** Replace `node.__dict__['meta']['nn_module_stack']` with attribute access + safe `.get()`, and skip nodes that can't be mapped back to a module name:
```python
def _module_stack_tail(n):
    stack = getattr(n, 'meta', None)
    if not stack: return None
    stack = stack.get('nn_module_stack')
    if not stack: return None
    return next(reversed(stack))
```

**Applied to:** [`ai8x-training/ai8x.py:2092-2161`](ai8x-training/ai8x.py#L2092-L2161) (local permanent fix) AND [`kaggle_setup/kaggle_notebook.py`](kaggle_setup/kaggle_notebook.py) `_patch_ai8x_apply_scales()` (in-place patch on Kaggle so re-bundle wasn't needed).

### 5.2 Failure #2 — `IndexError` in `update_optimizer` (multi-group optimizer)

**Symptom:** After fixing #1, the next epoch-50 attempt crashed at:
```
File "/kaggle/working/ai8x-training/ai8x.py", line 2027, in update_optimizer
    if old_groups[x]['params'][int(key)].shape == p.shape:
IndexError: list index out of range
```

**Root cause:** Two bugs in one function:
1. **Index mismatch.** `old_groups[x]['params'][int(key)]` mixes a per-group index `x` with a global state-dict key. PyTorch's optimizer state dict keys parameters by *global* sequential index across all groups. The original code assumed single-group optimizers and broke as soon as `--head-lr-mult` created two groups (backbone + heads).
2. **Silent loss of multi-group structure.** The function rebuilt the optimizer with flat `m.parameters()`, collapsing both groups into one — so even if the indexing had worked, `--head-lr-mult` would have silently died at QAT.

**Fix:** Rewrote `update_optimizer` to map old → new params by `id(Parameter)` (BN fusion preserves Parameter identity for conv weights/biases), preserve multi-group structure by iterating `old_groups` and filtering each to surviving params, and transfer state by Parameter identity:
```python
id_to_old_key = {}                       # id(Param) → global state key
for g in old_groups:
    for p in g['params']:
        id_to_old_key[id(p)] = next_key
surviving = {id(p) for p in m.parameters()}
new_group_dicts = [
    {**{k: v for k, v in g.items() if k != 'params'},
     'params': [p for p in g['params'] if id(p) in surviving]}
    for g in old_groups
]
# rebuild + transfer state...
```

**Applied to:** [`ai8x-training/ai8x.py:2008-2058`](ai8x-training/ai8x.py#L2008-L2058) AND `_patch_ai8x_update_optimizer()` in the Kaggle notebook.

### 5.3 Failure #3 — `torch.load weights_only=True` rejected the resume checkpoint

**Symptom:** When resuming from FP32 best.pth.tar:
```
_pickle.UnpicklingError: Weights only load failed. ...
WeightsUnpickler error: Unsupported global: GLOBAL torch.optim.adam.Adam was not an allowed global by default.
```

**Root cause:** PyTorch 2.6 flipped `torch.load`'s default to `weights_only=True`. Distiller checkpoints contain full Python objects (Adam optimizer, compression scheduler) which the new strict default refuses to unpickle. Affects `train.py` (3 bare `torch.load` calls) AND distiller's internal `apputils.load_checkpoint`.

**Fix:** Monkey-patch `torch.load` at the top of `train.py` so EVERY downstream call (ours + distiller's) defaults to `weights_only=False`:
```python
import torch
_orig_torch_load = torch.load
def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _torch_load_compat
```

**Applied to:** Only in `_patch_train_torch_load()` of the Kaggle notebook (the local `train.py` was deliberately left untouched per user preference — `train.py` is upstream toolchain code, this is purely an env-compat shim).

### 5.4 Failure #4 — `loaded state dict has a different number of parameter groups`

**Symptom:** With #3 fixed, the resume hit a new wall:
```
ValueError: loaded state dict has a different number of parameter groups
```

**Root cause:** Distiller's `_load_optimizer` at [checkpoint.py:155](ai8x-training/distiller/distiller/apputils/checkpoint.py#L155) builds the fresh optimizer with flat `model.parameters()` (always 1 group), then tries to load our 2-group saved state (`--head-lr-mult` makes backbone + heads). PyTorch's `Optimizer.load_state_dict` enforces group-count match.

**Fix:** Strip the optimizer state (and the compression scheduler that's bound to it) from the resume checkpoint before handing it to train.py. distiller's `_load_optimizer` then falls back to returning None, and [train.py:466](ai8x-training/train.py#L466) calls `create_optimizer(model, args)` which respects current `--head-lr-mult` and rebuilds the 2-group optimizer correctly.

```python
for _k in ("optimizer_state_dict", "optimizer_type", "compression_sched"):
    _ckpt.pop(_k, None)
```

**Cost:** Lose Adam moments from the FP32 phase. But:
1. They warm back up in ~10 steps (beta1=0.9 decays fast).
2. QAT's gradient regime differs from FP32 anyway — those moments would have decayed quickly even if preserved.

**Applied to:** Resume-checkpoint prep step in `kaggle_setup/kaggle_notebook.py`.

### 5.5 Failure #5 — LR scheduler `initial_lr` missing on resume

**Symptom:** With #4 fixed, training got further but now distiller's `file_config` blew up:
```
KeyError: "param 'initial_lr' is not specified in param_groups[0] when resuming scheduler with last_epoch >= 0."
```

**Root cause:** PyTorch 2.x's `_LRScheduler.__init__` requires every param group to have an `initial_lr` key when constructed with `last_epoch >= 0` (the resume case). Normally a scheduler sets `initial_lr = lr` on first construction (`last_epoch=-1`). Our fresh optimizer (built post-strip in #4) had never been attached to a scheduler, so `initial_lr` was missing.

**Fix:** Patch distiller's `dict_config` to seed `initial_lr = lr` on each param group right before the LR scheduler factory runs, but only when actually resuming:
```python
if resumed_epoch is not None and resumed_epoch >= 0:
    for _pg in optimizer.param_groups:
        _pg.setdefault('initial_lr', _pg['lr'])
```

**Applied to:** `_patch_distiller_initial_lr()` in `kaggle_setup/kaggle_notebook.py`.

### 5.6 Failure #6 — Post-training `test()` crash on orphan images

**Symptom:** Training completed all 100 epochs cleanly, then the post-training test phase crashed:
```
FileNotFoundError: 'datasets/widerface/val/labels/val_000116_detected.txt'
```

**Root cause:** `val/images/` contained 3 stray `*_detected.jpg` files (visualization outputs from some earlier debugging session) without matching `*_detected.txt` labels. `WiderFaceSSD.__getitem__` derives label paths from image stems, so it tries to open non-existent files. Didn't affect training (used a 10% slice of `train/`), only the final test.

**Fix:** Delete the 3 orphans locally; added defensive cleanup to `kaggle_eval_notebook.py` that removes any val/images file without a matching label, idempotently.

**Lesson:** Always validate that `len(images) == len(labels)` for your val/test sets before bundling. Now done up-front in the eval notebook.

### 5.7 Gotcha — Training-reported mAP is unreliable

Throughout the QAT phase, `train.py`'s output showed `mAP 0.0099` (essentially zero) for every validation epoch. This was alarming — it looked like the model was completely broken. But it wasn't.

**Why train.py lies:** `_validate()` concatenates *all batch images into a single image* before handing to torchmetrics' `MeanAveragePrecision`. Bounding boxes from different images get treated as multiple boxes on one giant image, which destroys per-image accumulation. On WiderFace specifically this yields near-zero mAP regardless of model quality.

**The standalone eval script** [`eval_widerface_difficulty.py`](ai8x-training/eval_widerface_difficulty.py) does it correctly — one image at a time, per-difficulty GT filtering. Use it. **Never trust training-loop mAP for WiderFace.**

### 5.8 Gotcha — eval script hardcoded to CPU

After downloading the QAT checkpoint, I tried to evaluate it locally on the WSL machine. QAT eval finished in ~7 min (BN fused = fewer ops). FP32 eval projected ~2.5 hours because the eval script had `torch_device = torch.device("cpu")` hardcoded, and `--no-qat` keeps BN layers attached.

**Fix:** Changed line to `torch.device("cuda" if torch.cuda.is_available() else "cpu")`. Re-ran on Kaggle T4: both evals in **~30 seconds each**.

---

## 6. Reproduction Steps

To re-train v2 or evaluate a future checkpoint, follow these in order:

### 6.1 Re-train from scratch

1. **Bundle the code + data:** `sh kaggle_setup/prepare_upload.sh` (produces `/tmp/ai8x_kaggle_bundle.tar.gz`, ~250 MB).
2. **Upload as Kaggle Dataset** (slug e.g. `vatsaldixit/widerface-on-max`).
3. **Create Kaggle Notebook**, accelerator = GPU T4 x1 or x2, Internet on.
4. **Attach the dataset.**
5. **Paste contents of [`kaggle_setup/kaggle_notebook.py`](kaggle_setup/kaggle_notebook.py)** into a cell; run.
6. **~3 hrs later**, download `qat_best.pth.tar` from the Output panel.

### 6.2 Resume from a saved FP32 best (skip wasted epochs)

1. Upload your `best.pth.tar` as a Kaggle Dataset (e.g. `vatsaldixit/widerface-fp32-best`).
2. Attach both datasets to the notebook.
3. The notebook auto-discovers `best.pth.tar`, overrides its `epoch` field to 49 → QAT activates at epoch 50 immediately, no FP32 epochs re-done.

### 6.3 Evaluate a checkpoint

1. Upload your `qat_best.pth.tar` (and `best.pth.tar` if comparing) to a Kaggle Dataset.
2. Create new Kaggle Notebook, attach both bundle dataset and checkpoints dataset.
3. Paste [`kaggle_setup/kaggle_eval_notebook.py`](kaggle_setup/kaggle_eval_notebook.py); run.
4. ~3 min later, you get the FP32-vs-QAT comparison table.

### 6.4 Local CPU evaluation (slow but possible)

```bash
cd /home/vdixit/vdixit_max78k/ai8x-training
pyenv exec python3 eval_widerface_difficulty.py \
    --checkpoint /path/to/qat_best.pth.tar \
    --model v2 \
    --device MAX78000 \
    --batch-size 64
```
~7 min for QAT (BN fused). FP32 (`--no-qat`) is 20× slower on CPU — use Kaggle GPU instead.

---

## 7. Files Touched / Created

### New files (this work)
- [`kaggle_setup/kaggle_notebook.py`](kaggle_setup/kaggle_notebook.py) — training notebook with 5 in-place patches + resume support
- [`kaggle_setup/kaggle_eval_notebook.py`](kaggle_setup/kaggle_eval_notebook.py) — eval notebook, self-contained
- [`kaggle_setup/prepare_upload.sh`](kaggle_setup/prepare_upload.sh) — bundle builder
- [`kaggle_setup/README.md`](kaggle_setup/README.md) — Kaggle setup walkthrough
- [`report_v2_kaggle_training.md`](report_v2_kaggle_training.md) — this file

### Modified upstream files (permanent fixes)
- [`ai8x-training/ai8x.py`](ai8x-training/ai8x.py) — `apply_scales` meta-access fix, `update_optimizer` rewrite
- [`ai8x-training/eval_widerface_difficulty.py`](ai8x-training/eval_widerface_difficulty.py) — `--model v1|v2` flag, CUDA auto-detect
- [`ai8x-training/datasets/widerface/val/images/`](ai8x-training/datasets/widerface/val/images/) — removed 3 orphan `*_detected.jpg` files

### Unmodified upstream files (patches applied only in-notebook on Kaggle)
- `ai8x-training/train.py` — `torch.load` weights_only shim
- `ai8x-training/distiller/distiller/config.py` — `initial_lr` seeding for resume
- `ai8x-training/distiller/distiller/apputils/execution_env.py` — lsb_release fallback

---

## 8. Open Questions / Future Work

1. **Easy mAP plateau at ~13%.** Training loss was still descending at epoch 81 (last best). Training longer (150-200 epochs) could push higher.
2. **Per-class NMS tuning.** `nms_score=0.05` is aggressive (high recall, low precision). Sweeping this threshold and reporting the best-F1 point might give a fairer comparison number for submission.
3. **V3 architecture.** [`ai8x-training/models/ai85net-tinierssd-face-v3.py`](ai8x-training/models/ai85net-tinierssd-face-v3.py) exists in the tree — if it's been designed with more capacity, the same Kaggle pipeline should run it unchanged (just swap `--model ai85tinierssdfacev3` and the `--model v3` eval flag — needs an entry added to `_MODEL_FILES` in the eval script).
4. **Quantization-aware augmentation tuning.** Mosaic probability stays at 0.5 throughout. Lowering it during QAT (where the model is fine-tuning, not learning features from scratch) might help convergence.
5. **WiderFace official benchmark.** The Easy/Medium/Hard split here is approximated by face-height thresholds (h ≥ 0.05 / 0.02 / all). The official WiderFace eval uses per-image difficulty annotations. Running the official Matlab/Python evaluator on the same predictions would let us compare against the published leaderboard.

---

## 9. Lessons Learned

1. **Upstream toolchains break on modern Python/PyTorch.** ADI's `ai8x-training` was last refreshed for PyTorch 2.3. Five separate compat bugs surfaced on PyTorch 2.6 + Python 3.12. Patching in the notebook (idempotent, doesn't touch the bundle) was the right escape valve — let us iterate fast without re-uploading 250 MB each time.
2. **Always have an in-place patcher pattern.** Once we had `_patch_distiller_lsb()` working, adding the four subsequent patches followed the same idempotent template. Set up the patching infrastructure early.
3. **Don't trust framework-reported metrics blindly.** train.py's mAP looked catastrophic (0.99% best). The model was actually fine — the metric code was wrong. Always have a known-good standalone evaluator.
4. **Strip what you can't reconstruct.** For the optimizer-resume issue, stripping the saved optimizer was simpler than trying to make distiller's loader smart enough to handle multi-group state. Compute cost: ~10 step warm-up. Engineering cost: zero.
5. **Local CPU is a trap for ML iteration.** Evaluation took 2.5 hrs on CPU vs 30 sec on T4. Whenever a single iteration crosses ~10 min on local, push to GPU.
6. **Validate dataset hygiene up front.** Three orphan `.jpg` files in val/ caused a crash 3 hours into a 3-hour training run (post-training test). A 10-line idempotent cleanup in the notebook now prevents the same class of issue indefinitely.

---

## 10. References

- v1 project report: [`report_facedet_max78000.md`](report_facedet_max78000.md)
- Demo log: [`demo_29_05.md`](demo_29_05.md)
- ADI reference model card: `ai8x-synthesis/trained/ai85-facedet-tinierssd-qat8.pth.tar`
- WiderFace dataset: http://shuoyang1213.me/WIDERFACE/ (locally at `ai8x-training/datasets/widerface/`)
- MAX78000 datasheet: see `ai8x-synthesis/sdk/Examples/MAX78000/CNN/facedet_tinierssd/`
