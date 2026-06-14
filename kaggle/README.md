# Kaggle T4 GPU training setup for ai85tinierssdfacev2 (Option D)

This directory packages everything needed to train the 20-layer Option D model
on a free Kaggle T4 GPU instance. Expected speedup over the WSL CPU baseline:
~5–10×. A full 30-epoch run that takes ~16 hours on the laptop should
finish in **~1.5–3 hours on a T4**, well within the 9-hour Kaggle session limit.

Kaggle free-tier quota: **30 hours/week of T4×2**. That's enough for ~10 full
training runs per week.

---

## What you need to do (10 minutes)

### 1. Create the upload tarball

From the project root:

```bash
sh kaggle_setup/prepare_upload.sh
```

This produces `/tmp/ai8x_kaggle_bundle.tar.gz` containing:
- Code: `train.py`, `ai8x.py`, `models/`, `datasets/widerface.py`,
  `policies/`, `parameters/`, `utils/`, distiller-subset (50 MB → 9 MB after
  stripping examples/tests)
- Warmstart checkpoint: `pretrained/ai85tinierssdfacev2_warmstart.pth.tar`
- Full WiderFace train + val images and YOLO-format labels

Final tarball: ~250 MB.

### 2. Upload as a Kaggle Dataset (one time)

1. Go to <https://www.kaggle.com/datasets> → **New Dataset**
2. Drag in `ai8x_kaggle_bundle.tar.gz`
3. Title: `ai8x-tinierssd-face-v2-optd-bundle` (or whatever you like)
4. Visibility: **Private** (recommended)
5. Click **Create**
6. Note the dataset slug shown in the URL, e.g. `your-username/ai8x-tinierssd-face-v2-optd-bundle`

### 3. Create a Kaggle Notebook

1. Go to <https://www.kaggle.com/code> → **New Notebook**
2. In the right sidebar:
   - **Accelerator**: GPU T4 x2 (use just 1 — `cuda:0`)
   - **Internet**: ON
   - **Add Data** → search and attach the dataset you uploaded above
3. Paste the contents of `kaggle_notebook.py` into the first cell
4. Update the `DATASET_SLUG` at the top of that cell to match your dataset
5. Run all cells

The notebook will:
- Extract the bundle into `/kaggle/working/ai8x-training/`
- Install pip deps from `requirements.txt`
- Symlink dataset into `/kaggle/input/...`
- Run the training script with output saved to `/kaggle/working/logs/`

### 4. Download trained checkpoint

When training finishes (or you stop the session):
- The best checkpoint will be at `/kaggle/working/logs/<timestamp>/qat_best.pth.tar`
- Click the file in the Output panel → Download

Bring it back here and continue the pipeline:
```bash
# Local: quantize + synth using the trained ckpt
cd /home/vdixit/vdixit_max78k/ai8x-synthesis
python quantize.py /path/to/downloaded/qat_best.pth.tar \
    trained/ai85-facedet-tinierssd-v2-q.pth.tar --device MAX78000
# then run ai8xize.py as we did for the smoke synthesis
```

---

## Notes

### Why the bundle approach (not a Git clone)

Kaggle notebooks have internet, so a clone is possible, but:
1. The WiderFace dataset isn't trivially downloadable mid-notebook
   (it needs auth or a Kaggle public mirror — both add friction).
2. Bundling guarantees reproducibility: you get the exact code + data + warmstart
   you trained on.
3. After the first upload, re-runs are zero-setup.

### What gets stripped from distiller

`prepare_upload.sh` strips `distiller/examples/`, `distiller/tests/`, and
`distiller/docs-src/` — they account for ~40 MB and aren't imported by
train.py. The core `distiller/distiller/` package is kept intact.

### If a session expires mid-training

Sessions are 9h cap; full 30-epoch run is well under that on T4. If you do
get cut off, the notebook saves checkpoints into `/kaggle/working/logs/`
which persist between sessions of the same notebook. Add `--resume-from`
pointing to the last checkpoint when re-running.

### Multi-GPU

T4×2 is offered but our model is small enough that single-GPU is plenty.
Adding DDP would require extending `train.py`'s `--gpus` arg with NCCL setup
and isn't worth the complexity for this run.

### What if Kaggle pricing/quotas change

The 30hr/week free quota is documented at
<https://www.kaggle.com/docs/efficient-gpu-usage>. If they reduce it,
alternatives with similar UX:
- Google Colab Free (T4, ~12h/day session)
- Google Colab Pro ($10/mo, ~16h/day on better GPUs)
- RunPod ($0.30/hr for RTX 3090, billed by minute)
