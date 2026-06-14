# =============================================================================
# Paste this into a single cell of your Kaggle notebook
# (or split across multiple cells -- each `#%%` marker is a natural split point)
#
# Before running:
#   1. Notebook Settings: Accelerator = GPU T4 x2, Internet = ON
#   2. Attach the Kaggle dataset where you uploaded ai8x_kaggle_bundle.tar.gz
#   3. Set DATASET_SLUG below to match your dataset's slug
# =============================================================================

# ---- USER: edit these ----------------------------------------------------
# 640x480 GRAYSCALE detector -- HIGH-RES RGB-TEACHER KNOWLEDGE DISTILLATION.
# The student is the deployable 640 gray model; the RetinaFace-ResNet50 teacher is fed
# a FULL-RES 1024x768 RGB view of the SAME augmented frame (dual-view dataloader
# widerface_dualkd_640gray -> the teacher view is stashed and read inside the teacher's
# forward). vs the old KD where the teacher only saw the gray-640 student upsampled,
# this gives the teacher real resolution + colour AND fixes a latent un-normalize bug
# (old path did x*128+128 assuming [-1,1] but the loader emits [0,1]; the hi-res path
# does x*255). Teacher detections below the student's smallest prior (~14 px) are
# size-filtered out (impossible targets). Image-level KD: teacher boxes re-encoded into
# the student's 12,740 priors. Targets the diagnosed weaknesses: under-confident faces.
#
# DATA: this run preps datasets/widerface as 1024x768 RGB at runtime (NOT 640 gray);
# the loader derives the 640 gray student + 1024 RGB teacher from it. Val/eval still
# downscale to 640 gray. So attach the SAME native-WIDER bundle (it carries the native
# zips); the notebook re-preps at 1024 RGB.
# ATTACH: (1) native-WIDER bundle (code + WIDER zips), (2) warm-start checkpoint = a
# SHIPPED (1.0,0.75)-anchor best.pth (the FP32 67/37/23 or FP32-cont 68.5/40/25.3),
# (3) RetinaFace ResNet50 weights (Resnet50_Final.pth) as a dataset (or TEACHER_GDOWN_ID).
# Output is FP32; QAT it afterwards (kaggle_notebook_640gray_qat.py) to deploy.
#
# ANCHORS: the model default is (1.0,0.75) -- the anchors EVERY shipped checkpoint was
# trained with. This run KEEPS them (NO _patch_aspect_ratios): the (0.75,0.48) re-tune
# was tried and reverted (didn't help mAP), and patching them here would corrupt the
# warm-start loc head. The hi-res teacher factory + dual-view loader + stash ship in the
# (re-bundled) repo code -- so NO retinaface runtime injection is needed.
#   - 30-epoch KD fine-tune from the (1.0,0.75) warm-start; lr 5e-4, StepLR /1.4 every 5; FP32
#   - LIVE plots of train/val loss + val mAP
DATASET_SLUG = "vatsaleth/widerface-640kd-hires-rgb"   # <-- the ai8x_kaggle_bundle_640kd_hires_rgb.tar.gz dataset

# ---- KD teacher (BIGGER model = resnet50) ----
TEACHER_BACKBONE = "resnet50"   # "resnet50" (BIG/strong) | "mobile0.25" (light fallback)
# distill 0.3 / student 0.7: keep the GT loss dominant so the teacher NUDGES the strong
# 68.51 warm-start (mainly confidence calibration) without dragging it down. The old
# 0.5/0.5 KD over-weighted a (then-broken) teacher and the warm-start mAP declined.
KD_TEMP, KD_DISTILL_WT, KD_STUDENT_WT = 4.0, 0.3, 0.7
TEACHER_GDOWN_ID = ""   # optional gdown id for Resnet50_Final.pth if not attached
# ---- hi-res teacher knobs (env-passed to train.py) ----
KD_TEACHER_CHUNK = "2"      # teacher forward sub-batch size (caps VRAM at 1024x768)
KD_MIN_FACE_H    = "0.012"  # drop teacher faces below this normalized height (~6 px; impossible)
# --------------------------------------------------------------------------

# %% --- Sanity check ------------------------------------------------------
import os, sys, subprocess, shutil
from pathlib import Path

print("Python:", sys.version.split()[0])
subprocess.run(["nvidia-smi", "-L"], check=True)

# %% --- Locate / extract bundle -------------------------------------------
# Kaggle's input mount path varies by notebook type:
#   /kaggle/input/<slug-title>/                       (most common)
#   /kaggle/input/datasets/<user>/<slug-title>/       (sometimes, esp. older / re-mounted)
# Also Kaggle auto-extracts tar.gz uploads on most accelerator images, so we
# look for either an extracted ai8x-training/ folder or the still-archived
# tarball. Auto-discover so layout doesn't matter.
WORK = Path("/kaggle/working")
TRAIN_DIR = WORK / "ai8x-training"


def _find_path(input_root="/kaggle/input"):
    """Return (src_extracted_dir, src_tarball_file) tuple. Either may be None."""
    extracted, tarball = None, None
    for dp, dns, fns in os.walk(input_root):
        # Stop descending once we've found one of each (saves time on big datasets)
        for d in dns:
            if d == "ai8x-training" and extracted is None:
                extracted = Path(dp) / d
        for f in fns:
            # Accept the hi-res KD bundle name first, then the older bundle names.
            if f in ("ai8x_kaggle_bundle_640kd_hires_rgb.tar.gz",
                     "ai8x_kaggle_bundle_640gray.tar.gz",
                     "ai8x_kaggle_bundle_224.tar.gz",
                     "ai8x_kaggle_bundle.tar.gz") and tarball is None:
                tarball = Path(dp) / f
        if extracted and tarball:
            break
    return extracted, tarball


src_extracted, src_tarball = _find_path()

if TRAIN_DIR.exists():
    print(f"Already mirrored at: {TRAIN_DIR}")
elif src_extracted is not None:
    # Kaggle auto-extracted somewhere -- mirror to /kaggle/working/ so pip
    # install -e distiller and any temp writes work (input is read-only).
    print(f"Found extracted dataset at: {src_extracted}")
    print(f"Mirroring to writable {TRAIN_DIR} (~250 MB, 10-30 s on Kaggle)...")
    shutil.copytree(src_extracted, TRAIN_DIR, symlinks=True)
    print(f"Mirrored to: {TRAIN_DIR}")
elif src_tarball is not None:
    sz_mb = src_tarball.stat().st_size // 1024 // 1024
    print(f"Extracting tarball ({sz_mb} MB) from {src_tarball}...")
    subprocess.run(["tar", "-xzf", str(src_tarball), "-C", str(WORK)], check=True)
    print(f"Extracted to: {TRAIN_DIR}")
else:
    raise FileNotFoundError(
        f"Could not find ai8x-training/ folder or ai8x_kaggle_bundle.tar.gz "
        f"anywhere under /kaggle/input. Check that the dataset is attached "
        f"(currently DATASET_SLUG={DATASET_SLUG!r}).")

# %% --- Install deps, install distiller, then force-patch tqdm -----------
# Ordering matters here:
#   1. Install everything from requirements files (skip GPU torch + ancient
#      pinned tqdm).
#   2. Install distiller editable WITH --no-deps. Distiller's requirements.txt
#      is a graveyard of ancient pins (tqdm==4.33.0, qgrid==1.1.1,
#      ipywidgets==7.4.2, gym==0.12.5, matplotlib~=3.0) that would clobber the
#      modern versions step 1 just installed. The compatible versions of every
#      distiller runtime dep are already covered by requirements-base/datasets.
#   3. Force-replace tqdm last. Even with --no-deps protection, this guarantees
#      train.py (and every transitive importer like huggingface_hub) sees a
#      tqdm with tqdm.contrib.concurrent.

# Packages to skip from requirements files:
#   - torch/torchvision/torchaudio: preserve Kaggle's GPU build
#   - tqdm: we force-install a modern version below; don't let a pinned req
#           install an old one in the meantime
#   - pyffmpeg: video-only lib, no matching dist for pinned version on Py3.12
SKIP_PACKAGES = {"torch", "torchvision", "torchaudio", "tqdm", "pyffmpeg"}


def collect_requirements(req_paths):
    pkgs = []
    seen = set()
    for p in req_paths:
        for raw in Path(p).read_text().splitlines():
            line = raw.strip()
            if (not line or line.startswith("#") or
                    line.startswith("-r ") or line.startswith("-e ")):
                continue
            name = line.split("==")[0].split(">=")[0].split("<=")[0].strip()
            if name in SKIP_PACKAGES:
                continue
            if line in seen:
                continue
            seen.add(line)
            pkgs.append(line)
    return pkgs


req_files = [
    TRAIN_DIR / "requirements-base.txt",
    TRAIN_DIR / "requirements-datasets.txt",
    TRAIN_DIR / "requirements-distiller.txt",
]
pkgs = collect_requirements(req_files)
print(f"Installing {len(pkgs)} packages from requirements files ...")

r = subprocess.run(
    [sys.executable, "-m", "pip", "install",
     "--quiet", "--no-warn-conflicts", *pkgs],
    check=False,
)
if r.returncode != 0:
    print(f"WARNING: pip exited {r.returncode} (optional deps may be missing; "
          f"verify step below will catch real failures)")

# Distiller's own runtime deps that aren't in requirements-base/datasets.
# Installed BEFORE distiller-with-no-deps so pip resolves them as a fresh batch
# at modern versions instead of distiller's ancient pins (xlsxwriter>=1.2.2
# becomes the latest; tabulate becomes 0.9 instead of 0.8.9 etc.).
# Pins skipped from distiller/requirements.txt and why:
#   - torch, torchvision    : preserve Kaggle's GPU build
#   - tqdm==4.33.0          : we force-install modern tqdm separately
#   - qgrid==1.1.1          : deprecated/abandoned, only used by example notebooks
#   - ipywidgets==7.4.2     : ancient pin, Kaggle's is newer; not used at runtime
#   - bqplot==0.11.5        : visualization only, not used at runtime
#   - graphviz==0.10.1      : ancient pin, not used by training path
#   - matplotlib~=3.0       : ancient pin, Kaggle's is newer
#   - jupyter, pytest, gym  : not needed for training
DISTILLER_EXTRA_DEPS = [
    "xlsxwriter>=1.2.2",
    "pydot",
    "tabulate",
    "pandas",
    "pretrainedmodels==0.7.4",
    "scikit-learn>=1.2.0",
]
print(f"Installing distiller's runtime deps ({len(DISTILLER_EXTRA_DEPS)}) ...")
subprocess.run(
    [sys.executable, "-m", "pip", "install",
     "--quiet", "--no-warn-conflicts", *DISTILLER_EXTRA_DEPS],
    check=False,
)

# Distiller itself as editable WITH --no-deps so its ancient pinned tqdm/qgrid/
# gym/... don't clobber the modern versions we just installed.
print("Installing distiller (editable, --no-deps) ...")
subprocess.run(
    [sys.executable, "-m", "pip", "install",
     "--quiet", "--no-warn-conflicts", "--no-deps",
     "-e", str(TRAIN_DIR / "distiller")],
    check=False,
)


def _patch_distiller_lsb():
    """Distiller calls lsb_release.get_lsb_information() at startup, but newer
    Ubuntu Python ships lsb_release with only get_distro_information(). We
    edit distiller/apputils/execution_env.py in place to fall back gracefully.
    Idempotent -- safe to re-run."""
    fp = TRAIN_DIR / "distiller" / "distiller" / "apputils" / "execution_env.py"
    if not fp.exists():
        print(f"  skipped: {fp} not found")
        return
    src = fp.read_text()
    OLD = "        logger.debug(\"OS: %s\", lsb_release.get_lsb_information()['DESCRIPTION'])"
    NEW = (
        "        if hasattr(lsb_release, 'get_lsb_information'):\n"
        "            logger.debug(\"OS: %s\", lsb_release.get_lsb_information()['DESCRIPTION'])\n"
        "        elif hasattr(lsb_release, 'get_distro_information'):\n"
        "            logger.debug(\"OS: %s\", lsb_release.get_distro_information().get('DESCRIPTION', 'unknown'))"
    )
    if NEW.split('\n')[0] in src:
        print(f"  distiller lsb_release patch already applied: {fp}")
        return
    if OLD not in src:
        print(f"  WARNING: expected line not found in {fp}; skipping patch")
        return
    fp.write_text(src.replace(OLD, NEW))
    print(f"  patched lsb_release call in {fp}")

print("Patching distiller for newer Ubuntu lsb_release API ...")
_patch_distiller_lsb()


def _patch_multiboxloss_focal_inplace():
    """The focal-loss branch in losses/multiboxloss.py uses .exp().clamp_()
    which is an in-place op on autograd's saved tensor and crashes the
    backward pass. Replace with non-in-place .exp(). Idempotent."""
    fp = TRAIN_DIR / "losses" / "multiboxloss.py"
    if not fp.exists():
        print(f"  skipped: {fp} not found")
        return
    src = fp.read_text()
    OLD = "pt = log_pt.exp().clamp_(min=1e-8, max=1.0)"
    NEW = "pt = log_pt.exp()  # patched: no in-place clamp (broke autograd)"
    if NEW in src:
        print(f"  multiboxloss focal patch already applied: {fp}")
        return
    if OLD not in src:
        print(f"  no in-place clamp_ found in {fp}; nothing to patch")
        return
    fp.write_text(src.replace(OLD, NEW))
    print(f"  patched focal-loss in-place clamp in {fp}")

print("Patching multiboxloss for autograd compatibility ...")
_patch_multiboxloss_focal_inplace()


def _patch_cosine_eta_min():
    """Bump cosine_lr_qat_only.yaml eta_min from 1e-5 to 3e-5 so the late-epoch
    LR stays above the focal-loss damping zone. Idempotent."""
    fp = TRAIN_DIR / "policies" / "cosine_lr_qat_only.yaml"
    if not fp.exists():
        print(f"  skipped: {fp} not found")
        return
    src = fp.read_text()
    OLD = "eta_min: 0.00001"
    NEW = "eta_min: 0.00003  # patched up from 1e-5 for focal-loss compat"
    if NEW in src:
        print(f"  cosine eta_min patch already applied: {fp}")
        return
    if OLD not in src:
        print(f"  no eta_min=0.00001 found in {fp}; nothing to patch")
        return
    fp.write_text(src.replace(OLD, NEW))
    print(f"  bumped cosine eta_min 1e-5 -> 3e-5 in {fp}")

print("Patching cosine LR floor ...")
_patch_cosine_eta_min()


def _patch_validate_per_image_map():
    """Fix the in-training mAP in train.py _validate().

    The original code torch.cat's every image in a batch into a SINGLE preds
    dict and a SINGLE gt dict before calling torchmetrics MeanAveragePrecision,
    which matches preds<->targets POSITIONALLY (one dict per image). Pooling a
    whole batch into one dict mixes boxes across images, so the reported mAP is
    meaningless AND non-monotonic -- and since is_best is chosen by this mAP, the
    WRONG epoch gets saved as best.pth.tar. This rewrites the block to build one
    (pred, gt) dict per image. Idempotent."""
    fp = TRAIN_DIR / "train.py"
    src = fp.read_text()
    OLD = (
        "                    # Filter images with only background box\n"
        "                    filtered_list = list(\n"
        "                        filter(lambda elem: not (len(elem[1]) == 1 and elem[1][0] == 0),\n"
        "                               zip(det_boxes_batch, det_labels_batch, det_scores_batch))\n"
        "                    )\n"
        "\n"
        "                    # Update mAP Calculator\n"
        "                    if filtered_list:\n"
        "                        filtered_all_images_boxes, filtered_all_images_labels, \\\n"
        "                            filtered_all_images_scores = zip(*filtered_list)\n"
        "\n"
        "                        # mAP calculator uses 0-indexed class labels\n"
        "                        filtered_all_images_labels = [e - 1 for e in filtered_all_images_labels]\n"
        "\n"
        "                        # Prepare truths\n"
        "                        boxes = torch.cat(target[0])\n"
        "                        labels = torch.cat(labels_list_for_map)\n"
        "\n"
        "                        gt = [{'boxes': boxes, 'labels': labels}]\n"
        "\n"
        "                        # Prepare predictions\n"
        "                        pred_boxes = torch.cat(filtered_all_images_boxes)\n"
        "                        pred_scores = torch.cat(filtered_all_images_scores)\n"
        "                        pred_labels = torch.cat(filtered_all_images_labels)\n"
        "\n"
        "                        preds = [\n"
        "                            {'boxes': pred_boxes, 'scores': pred_scores, 'labels': pred_labels}\n"
        "                        ]\n"
        "\n"
        "                        # Update mAP calculator\n"
        "                        map_calculator.update(preds=preds, target=gt)\n"
        "                        have_mAP = True"
    )
    NEW = (
        "                    # PATCHED: build ONE (pred, gt) dict PER IMAGE.\n"
        "                    # torchmetrics matches preds<->targets positionally;\n"
        "                    # the old code cat'd the whole batch into one dict,\n"
        "                    # corrupting mAP and is_best selection.\n"
        "                    preds, gt = [], []\n"
        "                    for img_i in range(len(target[0])):\n"
        "                        db = det_boxes_batch[img_i]\n"
        "                        dl = det_labels_batch[img_i]\n"
        "                        ds = det_scores_batch[img_i]\n"
        "                        if len(dl) == 1 and int(dl[0]) == 0:\n"
        "                            db = db.new_zeros((0, 4))\n"
        "                            ds = ds.new_zeros((0,))\n"
        "                            dl = dl.new_zeros((0,), dtype=dl.dtype)\n"
        "                        else:\n"
        "                            dl = dl - 1  # mAP calculator uses 0-indexed labels\n"
        "                        preds.append({'boxes': db, 'scores': ds, 'labels': dl})\n"
        "                        gt.append({'boxes': target[0][img_i],\n"
        "                                   'labels': labels_list_for_map[img_i]})\n"
        "\n"
        "                    map_calculator.update(preds=preds, target=gt)\n"
        "                    have_mAP = True"
    )
    # Idempotency: match BOTH the in-notebook marker and the now-permanent
    # baked-in fix in the bundled train.py (comment "Build ONE (pred, gt) dict
    # PER IMAGE"). Common substring below detects either state.
    if "ONE (pred, gt) dict PER IMAGE" in src:
        print(f"  _validate per-image mAP fix already present in {fp} (skipping)")
        return
    if OLD not in src:
        raise RuntimeError(
            f"_validate per-image mAP patch: anchor block not found in {fp}. "
            "train.py may have changed; update _patch_validate_per_image_map().")
    fp.write_text(src.replace(OLD, NEW))
    print(f"  rewrote _validate() to per-image mAP dicts in {fp}")

print("Patching _validate() per-image mAP ...")
_patch_validate_per_image_map()


def _patch_tolerant_lean_load():
    """Make --exp-load-weights-from tolerate a PARTIAL state_dict so we can
    warm-start v3's backbone from a v2 checkpoint whose detection-head keys have
    different names (v2 loc_fire4/9/10/conv12_2 vs v3 loc_A/B/C/D).

    distiller's load_lean_checkpoint -> load_checkpoint(strict=False) still
    RAISES on any missing key, so a v2->v3 load would crash on v3's heads. We
    edit the FILE (train.py runs as a subprocess, so a runtime monkeypatch in
    this process would NOT take effect) to short-circuit the lean path: keep
    only keys matching the model by name AND shape, load non-strictly, and leave
    the renamed heads at init. Idempotent."""
    fp = TRAIN_DIR / "distiller" / "distiller" / "apputils" / "checkpoint.py"
    if not fp.exists():
        raise RuntimeError(f"tolerant lean-load patch: {fp} not found")
    src = fp.read_text()
    ANCHOR = "    anomalous_keys = model.load_state_dict(checkpoint['state_dict'], strict)\n"
    BLOCK = (
        "    if lean_checkpoint:\n"
        "        # WARM-START / partial load: keep only checkpoint keys matching\n"
        "        # the model by name AND shape, then load non-strictly. Lets a\n"
        "        # related-arch checkpoint (v2 backbone -> v3 with renamed heads)\n"
        "        # transfer its backbone; mismatched tensors stay at model init.\n"
        "        _msd = model.state_dict()\n"
        "        _sd = checkpoint['state_dict']\n"
        "        _matched = {k: v for k, v in _sd.items()\n"
        "                    if k in _msd and _msd[k].shape == v.shape}\n"
        "        msglogger.info(\"Lean/partial load: matched %d/%d tensors by \"\n"
        "                       \"name+shape (%d left at model init)\",\n"
        "                       len(_matched), len(_msd), len(_msd) - len(_matched))\n"
        "        model.load_state_dict(_matched, strict=False)\n"
        "        if model_device is not None:\n"
        "            model.to(model_device)\n"
        "        msglogger.info(\"=> loaded 'state_dict' (lean/partial) from '%s'\",\n"
        "                       str(chkpt_file))\n"
        "        return model, None, None, 0\n"
        "\n"
    )
    if "WARM-START / partial load" in src:
        print(f"  tolerant lean-load patch already applied: {fp}")
        return
    if ANCHOR not in src:
        raise RuntimeError(
            f"tolerant lean-load patch: anchor not found in {fp}. "
            "checkpoint.py may have changed; update _patch_tolerant_lean_load().")
    fp.write_text(src.replace(ANCHOR, BLOCK + ANCHOR, 1))
    print(f"  installed tolerant (partial, name+shape) lean-load in {fp}")

print("Patching lean-load for partial warm-start ...")
_patch_tolerant_lean_load()


def _patch_ai8x_apply_scales():
    """Make ai8x.apply_scales() robust to FX nodes missing 'meta' in __dict__.

    The bundled ai8x.py uses `node.__dict__['meta']['nn_module_stack']`, which
    raises KeyError on torch versions / trace paths where `meta` isn't stored
    directly in the instance dict (newer torch, torch.compile, make_fx).
    Replace with attribute access + safe .get() and skip un-mappable nodes.
    Idempotent.
    """
    fp = TRAIN_DIR / "ai8x.py"
    src = fp.read_text()
    if "_module_stack_tail" in src:
        print(f"  ai8x apply_scales patch already applied: {fp}")
        return
    if "node_prev.__dict__['meta']" not in src:
        print(f"  WARNING: expected __dict__['meta'] pattern not found in {fp}")
        return

    helper = (
        "    def _module_stack_tail(n):\n"
        "        stack = getattr(n, 'meta', None)\n"
        "        if not stack:\n"
        "            return None\n"
        "        stack = stack.get('nn_module_stack')\n"
        "        if not stack:\n"
        "            return None\n"
        "        return next(reversed(stack))\n\n"
    )

    # Insert helper right before the traversal loop
    marker = "    # Model graph traversal for finding the adds, concats and previous layers"
    if marker in src and helper not in src:
        src = src.replace(marker, helper + marker, 1)

    # Branch 1: torch.add / torch.cat
    old1 = (
        "                if any(op_name in name_prev for op_name in op_names):\n"
        "                    if node_prev in nodes_to_search:\n"
        "                        node_prev_name = next(reversed(node_prev.__dict__['meta']\n"
        "                                                       ['nn_module_stack']))\n"
        "                        if \"torch.add\" in name:\n"
        "                            node_name = next(reversed(node.__dict__['meta']['nn_module_stack']))\n"
        "                            adds[node_prev_name] = node_name\n"
        "                        elif \"torch.cat\" in name:\n"
        "                            concats[node_prev_name] = str(node)\n"
        "                        nodes_to_search.pop(nodes_to_search.index(node_prev))"
    )
    new1 = (
        "                if any(op_name in name_prev for op_name in op_names):\n"
        "                    if node_prev in nodes_to_search:\n"
        "                        node_prev_name = _module_stack_tail(node_prev)\n"
        "                        node_name = _module_stack_tail(node)\n"
        "                        if node_prev_name is None or node_name is None:\n"
        "                            nodes_to_search.pop(nodes_to_search.index(node_prev))\n"
        "                            continue\n"
        "                        if \"torch.add\" in name:\n"
        "                            adds[node_prev_name] = node_name\n"
        "                        elif \"torch.cat\" in name:\n"
        "                            concats[node_prev_name] = str(node)\n"
        "                        nodes_to_search.pop(nodes_to_search.index(node_prev))"
    )
    if old1 not in src:
        print(f"  WARNING: branch-1 pattern not found in {fp}; aborting patch")
        return
    src = src.replace(old1, new1, 1)

    # Branch 2: conv/linear -> conv/linear
    old2 = (
        "                if any(op_name in name_prev for op_name in op_names):\n"
        "                    if node_prev in nodes_to_search:\n"
        "                        node_prev_name = next(reversed(node_prev.__dict__['meta']\n"
        "                                                       ['nn_module_stack']))\n"
        "                        node_name = next(reversed(node.__dict__['meta']['nn_module_stack']))\n"
        "                        if prevs.get(str(node_name)) is None:"
    )
    new2 = (
        "                if any(op_name in name_prev for op_name in op_names):\n"
        "                    if node_prev in nodes_to_search:\n"
        "                        node_prev_name = _module_stack_tail(node_prev)\n"
        "                        node_name = _module_stack_tail(node)\n"
        "                        if node_prev_name is None or node_name is None:\n"
        "                            nodes_to_search.pop(nodes_to_search.index(node_prev))\n"
        "                            continue\n"
        "                        if prevs.get(str(node_name)) is None:"
    )
    if old2 not in src:
        print(f"  WARNING: branch-2 pattern not found in {fp}; aborting patch")
        return
    src = src.replace(old2, new2, 1)

    fp.write_text(src)
    print(f"  patched apply_scales meta access in {fp}")


print("Patching ai8x.apply_scales for FX node meta robustness ...")
_patch_ai8x_apply_scales()


def _patch_ai8x_update_optimizer():
    """Fix two bugs in ai8x.update_optimizer() that trigger at QAT activation
    (epoch == qat_policy.start_epoch):

      1. IndexError on multi-param-group optimizers. The original code does
         `old_groups[x]['params'][int(key)]`, mixing a per-group index `x`
         with a global state-dict key. Crashes whenever the optimizer has
         more than one param group (we use one: --head-lr-mult creates
         backbone+heads groups).

      2. Silent loss of multi-group structure. The original rebuilds the
         optimizer with flat `m.parameters()`, collapsing all groups into
         one — so --head-lr-mult is silently lost for the QAT phase.

    The patch swaps both bugs for a single correct implementation: rebuild
    groups one-by-one, filter to surviving (post-BN-fusion) params, transfer
    optimizer state by Parameter identity. Idempotent.
    """
    fp = TRAIN_DIR / "ai8x.py"
    src = fp.read_text()
    if "id_to_old_key" in src:
        print(f"  ai8x update_optimizer patch already applied: {fp}")
        return

    OLD = (
        "def update_optimizer(m, optimizer):\n"
        "    \"\"\"\n"
        "    Update optimizer after model 'm' had a batchnorm fusion.\n"
        "    This is needed to update the optimizer state_dict to match the new model parameters.\n"
        "    \"\"\"\n"
        "    old_state_dict = optimizer.state_dict()\n"
        "    old_groups = optimizer.param_groups\n"
        "    optimizer = type(optimizer)(m.parameters(), **optimizer.defaults)\n"
        "    new_state_dict = optimizer.state_dict()\n"
        "    groups = optimizer.param_groups\n"
        "\n"
        "    for x, g in enumerate(groups):\n"
        "        key_reduce = 0\n"
        "        for p in g['params']:\n"
        "            if (len(p.shape) == 1 and p.shape[0] == 1):\n"
        "                continue\n"
        "            nf_keys = []\n"
        "            for key in old_state_dict['state'].keys():\n"
        "                sub_keys = old_state_dict['state'][key].keys()\n"
        "                if old_groups[x]['params'][int(key)].shape == p.shape:\n"
        "                    for y, sub_key in enumerate(sub_keys):\n"
        "                        if y == 0:\n"
        "                            new_state_dict['state'][key-key_reduce] = \\\n"
        "                                {sub_key: old_state_dict['state'][key][sub_key]}\n"
        "                        else:\n"
        "                            new_state_dict['state'][key-key_reduce][sub_key] = \\\n"
        "                                old_state_dict['state'][key][sub_key]\n"
        "                    old_state_dict['state'].pop(key)\n"
        "                    break\n"
        "                nf_keys.append(key)\n"
        "                key_reduce += 1\n"
        "            for key in nf_keys:\n"
        "                old_state_dict['state'].pop(key)\n"
        "        for key in old_state_dict['param_groups'][x].keys():\n"
        "            if key != 'params':\n"
        "                new_state_dict['param_groups'][x][key] = \\\n"
        "                    old_state_dict['param_groups'][x][key]\n"
        "\n"
        "    optimizer.load_state_dict(new_state_dict)\n"
        "    return optimizer\n"
    )
    NEW = (
        "def update_optimizer(m, optimizer):\n"
        "    \"\"\"Rebuild optimizer after BN fusion; preserves multi-group structure\n"
        "    (for --head-lr-mult) and transfers per-param state by Parameter identity.\"\"\"\n"
        "    old_state_dict = optimizer.state_dict()\n"
        "    old_groups = optimizer.param_groups\n"
        "\n"
        "    id_to_old_key = {}\n"
        "    old_key = 0\n"
        "    for g in old_groups:\n"
        "        for p in g['params']:\n"
        "            id_to_old_key[id(p)] = old_key\n"
        "            old_key += 1\n"
        "\n"
        "    surviving = {id(p) for p in m.parameters()}\n"
        "\n"
        "    new_group_dicts = []\n"
        "    for g in old_groups:\n"
        "        g_new = {k: v for k, v in g.items() if k != 'params'}\n"
        "        g_new['params'] = [p for p in g['params'] if id(p) in surviving]\n"
        "        new_group_dicts.append(g_new)\n"
        "\n"
        "    new_optimizer = type(optimizer)(new_group_dicts, **optimizer.defaults)\n"
        "\n"
        "    transferred_state = {}\n"
        "    new_key = 0\n"
        "    for g in new_group_dicts:\n"
        "        for p in g['params']:\n"
        "            ok = id_to_old_key.get(id(p))\n"
        "            if ok is not None and ok in old_state_dict['state']:\n"
        "                transferred_state[new_key] = old_state_dict['state'][ok]\n"
        "            new_key += 1\n"
        "\n"
        "    new_state_dict = new_optimizer.state_dict()\n"
        "    new_state_dict['state'] = transferred_state\n"
        "    new_optimizer.load_state_dict(new_state_dict)\n"
        "    return new_optimizer\n"
    )
    if OLD not in src:
        print(f"  WARNING: expected update_optimizer body not found in {fp}; skipping patch")
        return
    fp.write_text(src.replace(OLD, NEW, 1))
    print(f"  patched update_optimizer in {fp}")


print("Patching ai8x.update_optimizer for multi-group / state-key correctness ...")
_patch_ai8x_update_optimizer()


def _patch_train_torch_load():
    """Restore PyTorch <2.6 torch.load default of weights_only=False.

    Kaggle ships torch >= 2.6, where torch.load defaults to weights_only=True
    and refuses to unpickle full distiller checkpoints (they contain Adam
    optimizer objects, compression_scheduler state, etc.). The original
    train.py has three bare torch.load() calls; distiller's load_checkpoint
    has more. Cheapest fix: monkey-patch torch.load at the top of train.py
    so EVERY downstream call (ours + distiller's) gets weights_only=False.
    Idempotent.
    """
    fp = TRAIN_DIR / "train.py"
    src = fp.read_text()
    if "_torch_load_compat" in src:
        print(f"  train.py torch.load patch already applied: {fp}")
        return
    OLD = (
        "import torch\n"
        "import torch.distributed\n"
    )
    NEW = (
        "import torch\n"
        "# Kaggle compat: torch 2.6 default weights_only=True rejects full\n"
        "# distiller checkpoints. Restore legacy load behavior globally so\n"
        "# both train.py's and distiller's torch.load calls succeed. All\n"
        "# checkpoints loaded here come from our own runs (trusted source).\n"
        "_orig_torch_load = torch.load\n"
        "def _torch_load_compat(*args, **kwargs):\n"
        "    kwargs.setdefault('weights_only', False)\n"
        "    return _orig_torch_load(*args, **kwargs)\n"
        "torch.load = _torch_load_compat\n"
        "\n"
        "import torch.distributed\n"
    )
    if OLD not in src:
        print(f"  WARNING: expected 'import torch' block not found in {fp}; skipping patch")
        return
    fp.write_text(src.replace(OLD, NEW, 1))
    print(f"  patched train.py torch.load default in {fp}")


print("Patching train.py torch.load for PyTorch 2.6 weights_only=True default ...")
_patch_train_torch_load()


def _patch_distiller_initial_lr():
    """Populate `initial_lr` on optimizer param groups before LR scheduler
    construction so resume (last_epoch >= 0) succeeds on PyTorch 2.x.

    PyTorch's _LRScheduler.__init__ enforces that every param group has
    `initial_lr` set when constructed with `last_epoch >= 0`. Normally a
    scheduler sets `initial_lr = lr` on first construction (last_epoch=-1).
    When we resume but the optimizer is fresh (no prior scheduler attachment),
    `initial_lr` is missing and torch raises KeyError. Patch dict_config to
    seed `initial_lr` from `lr` on each param group just before the LR
    scheduler factory runs. Idempotent.
    """
    fp = TRAIN_DIR / "distiller" / "distiller" / "config.py"
    src = fp.read_text()
    if "# ai8x-kaggle: seed initial_lr" in src:
        print(f"  distiller initial_lr patch already applied: {fp}")
        return
    OLD = (
        "        # Any changes to the optimizer caused by a quantizer have occurred by now, so safe to create LR schedulers\n"
        "        lr_schedulers = __factory('lr_schedulers', model, sched_dict, optimizer=optimizer,\n"
        "                                  last_epoch=(resumed_epoch if resumed_epoch is not None else -1))\n"
    )
    NEW = (
        "        # Any changes to the optimizer caused by a quantizer have occurred by now, so safe to create LR schedulers\n"
        "        # ai8x-kaggle: seed initial_lr on each param group so PyTorch 2.x\n"
        "        # accepts last_epoch >= 0 when resuming. Required when the optimizer\n"
        "        # was freshly created (e.g. checkpoint had no optimizer state).\n"
        "        if resumed_epoch is not None and resumed_epoch >= 0:\n"
        "            for _pg in optimizer.param_groups:\n"
        "                _pg.setdefault('initial_lr', _pg['lr'])\n"
        "            if loss_optimizer is not None:\n"
        "                for _pg in loss_optimizer.param_groups:\n"
        "                    _pg.setdefault('initial_lr', _pg['lr'])\n"
        "        lr_schedulers = __factory('lr_schedulers', model, sched_dict, optimizer=optimizer,\n"
        "                                  last_epoch=(resumed_epoch if resumed_epoch is not None else -1))\n"
    )
    if OLD not in src:
        print(f"  WARNING: expected lr_schedulers factory call not found in {fp}; skipping patch")
        return
    fp.write_text(src.replace(OLD, NEW, 1))
    print(f"  patched dict_config initial_lr seeding in {fp}")


print("Patching distiller for LR scheduler resume initial_lr requirement ...")
_patch_distiller_initial_lr()


def _patch_widerface_curated_aug():
    """CURATED aug for widerface_aug: horizontal flip, grayscale, colour jitter
    (incl. brightness), zoom-IN (SSD crop). Drops face-SHRINKING mosaic + zoom-out
    and noisy CLAHE/sharpness/blur/motion-blur/CutOut. Edits datasets/widerface.py
    in the tree (train.py is a subprocess -> file edit required). Idempotent."""
    fp = TRAIN_DIR / "datasets" / "widerface.py"
    src = fp.read_text()
    if "CURATED AUG OVERRIDES" in src:
        print(f"  curated-aug patch already applied: {fp}")
        return
    OLD = ('def widerface_aug(data, load_train=True, load_test=True):\n'
           '    """All faces + full augmentation pipeline (mosaic + SSD expand/crop + photometric)."""\n'
           "    (data_dir, args) = data\n"
           "    root = os.path.join(data_dir, 'widerface')\n"
           '    train_ds = WiderFaceSSD(root=root, split="train", augment=True) if load_train else None')
    NEW = ('def widerface_aug(data, load_train=True, load_test=True):\n'
           '    """CURATED aug: hflip + grayscale + colour-jitter(+brightness) + zoom-IN only."""\n'
           "    (data_dir, args) = data\n"
           "    root = os.path.join(data_dir, 'widerface')\n"
           '    train_ds = WiderFaceSSD(root=root, split="train", augment=True,\n'
           "                            mosaic_prob=0.0, expand_prob=0.0, crop_prob=0.5) if load_train else None")
    if OLD not in src:
        raise RuntimeError(f"curated-aug: widerface_aug loader anchor not found in {fp}")
    src = src.replace(OLD, NEW, 1)
    src += (
        "\n\n# === CURATED AUG OVERRIDES (Variant F) ===\n"
        "_RANDOM_CLAHE = lambda x: x        # off\n"
        "_RANDOM_SHARPNESS = lambda x: x    # off\n"
        "_RANDOM_BLUR = lambda x: x         # off\n"
        "_RANDOM_MOTION_BLUR = lambda x: x  # off\n"
        "_RANDOM_ERASING = lambda x: x      # CutOut off\n"
    )
    fp.write_text(src)
    print(f"  applied CURATED aug (hflip+grayscale+colourjitter+zoom-in) in {fp}")

print("Skipping curated-aug patch (curated set baked into widerface_aug_640gray loader).")
# _patch_widerface_curated_aug()  # SKIPPED: widerface_aug_640gray is already curated


def _patch_objdet_params_tier23():
    """TIER 2+3: edit obj_detection_params_facedet_rebaseline.yaml --
    alpha 2->1 (rebalance toward classifier -> higher confidence),
    neg_pos_ratio 3->5 (harder background mining), nms max_overlap 0.5->0.4 (tighter NMS).
    Tier 4 (focal) intentionally NOT applied -- focal stays OFF (plain CE + HNM). Idempotent."""
    fp = TRAIN_DIR / "parameters" / "obj_detection_params_facedet_rebaseline.yaml"
    src = fp.read_text()
    if "TIER23" in src:
        print(f"  objdet params tier234 already applied: {fp}")
        return
    src = src.replace("alpha: 2", "alpha: 1  # TIER23 (was 2)", 1)
    src = src.replace("neg_pos_ratio: 3", "neg_pos_ratio: 5  # TIER23 (was 3)", 1)
    src = src.replace("max_overlap: 0.5", "max_overlap: 0.4  # TIER23 tighter NMS (was 0.5)", 1)
    fp.write_text(src)
    print("  patched objdet params: alpha=1, neg_pos_ratio=5, max_overlap=0.4 (focal OFF)")

print("Patching obj-detection params (Tier 2/3) ...")
_patch_objdet_params_tier23()


def _patch_model_small_anchor():
    """Shrink the FINEST anchor: obj_scales['fire4'] 0.15 -> 0.06 (0.06*224 ~= 13px)
    so the smallest prior can match tiny WiderFace faces (median ~3-6px in the 224
    input) instead of ~34px. Anchors are decoded in software (detect_objects), so
    this does NOT touch the conv graph / head dims / n_priors / MAX78000 fit.
    Idempotent."""
    fp = TRAIN_DIR / "models" / "ai85net-tinierssd-face-v2.py"
    src = fp.read_text()
    if "SMALL_ANCHOR" in src:
        print(f"  small-anchor patch already applied: {fp}")
        return
    OLD = "        'fire4':    0.15,"
    NEW = "        'fire4':    0.06,  # SMALL_ANCHOR (was 0.15) -> finest prior ~13px"
    if OLD not in src:
        raise RuntimeError("small-anchor: obj_scales['fire4'] anchor not found")
    src = src.replace(OLD, NEW, 1)
    fp.write_text(src)
    print("  shrank fire4 obj_scale 0.15 -> 0.06 (finest anchor ~13px for tiny faces)")

print("Skipping small-anchor patch (H anchors baked into ai85tinierssdface640).")


def _patch_matching_threshold():
    """Set the positive-matching IoU threshold to 0.40 (RE-TUNED for 640, between
    H's 0.35 tiny-face crutch and the 0.5 default): at 640 faces align better with
    anchors so a higher threshold is achievable, but the geometric x2.2 anchor ladder
    still leaves IoU gaps between octaves so 0.5 would drop in-between faces. (a) add
    it to the params yaml; (b) make train.py pass it into MultiBoxLoss (it currently
    uses the 0.5 default). Idempotent."""
    # (a) params yaml
    yp = TRAIN_DIR / "parameters" / "obj_detection_params_facedet_rebaseline.yaml"
    y = yp.read_text()
    if "threshold:" in y:
        print("  threshold already in params yaml")
    else:
        y = y.replace("  focal_alpha: 0.25",
                      "  threshold: 0.40  # 640 re-tune: between H's 0.35 and default 0.5\n  focal_alpha: 0.25", 1)
        yp.write_text(y)
        print("  added multi_box_loss.threshold: 0.40 to params yaml")
    # (b) train.py MultiBoxLoss construction
    tp = TRAIN_DIR / "train.py"
    tt = tp.read_text()
    if "threshold=_mbl.get(" in tt:
        print("  train.py already passes threshold")
        return
    OLD = ("        criterion = MultiBoxLoss(priors_cxcy=model.priors_cxcy,\n"
           "                                 alpha=_mbl['alpha'],")
    NEW = ("        criterion = MultiBoxLoss(priors_cxcy=model.priors_cxcy,\n"
           "                                 threshold=_mbl.get('threshold', 0.5),\n"
           "                                 alpha=_mbl['alpha'],")
    if OLD not in tt:
        raise RuntimeError("threshold: MultiBoxLoss construction anchor not found in train.py")
    tt = tt.replace(OLD, NEW, 1)
    tp.write_text(tt)
    print("  train.py now passes threshold (0.40) from yaml into MultiBoxLoss")

print("Patching matching IoU threshold 0.5 -> 0.40 (640 re-tune) ...")
_patch_matching_threshold()



def _force_install_tqdm():
    """Replace whatever tqdm Python finds with a known-good version (>=4.65).

    Always replaces, even if files look present, because distiller's install
    pinned tqdm==4.33.0 (no tqdm.contrib.concurrent) and we cannot trust the
    on-disk state after that. Uses in-place replacement at the location Python
    actually resolves -- PYTHONPATH games don't survive conda's sys.path order.
    """
    import importlib.util, shutil as _sh
    # Make sure modern tqdm is installed at the normal site-packages location.
    subprocess.run(
        [sys.executable, "-m", "pip", "install",
         "--quiet", "--upgrade", "--force-reinstall", "--no-deps",
         "tqdm>=4.65"],
        check=True,
    )
    # Sanity: locate it and confirm tqdm.contrib.concurrent is now on disk.
    spec = importlib.util.find_spec("tqdm")
    if spec is None:
        raise RuntimeError("tqdm install vanished -- pip silently failed?")
    tqdm_dir = Path(spec.origin).parent
    needed = tqdm_dir / "contrib" / "concurrent.py"
    if not needed.exists():
        # Fallback: download fresh tqdm to temp and overlay onto the real dir.
        print(f"force-install left tqdm at {tqdm_dir} still missing "
              f"contrib/concurrent.py -- overlaying from a clean download ...")
        tmp = Path("/kaggle/working/_tqdm_src")
        _sh.rmtree(str(tmp), ignore_errors=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install",
             "--target", str(tmp), "--no-deps", "--quiet", "tqdm>=4.65"],
            check=True,
        )
        new_tqdm = tmp / "tqdm"
        _sh.rmtree(str(tqdm_dir))
        _sh.copytree(str(new_tqdm), str(tqdm_dir))
        _sh.rmtree(str(tmp), ignore_errors=True)
    print(f"tqdm ready at {tqdm_dir}")


_force_install_tqdm()

# Verify in a fresh subprocess that all critical imports resolve.
verify = subprocess.run(
    [sys.executable, "-c", (
        "import tqdm, tqdm.contrib.concurrent;"
        "import pytorch_metric_learning;"
        "import torchmetrics;"
        "import torchmetrics.detection;"
        "import huggingface_hub.hf_api;"  # the actual importer that crashed train.py
        "import torch;"
        "print(f'torch {torch.__version__} (cuda={torch.cuda.is_available()}) '"
        "f'tqdm {tqdm.__version__}  pml {pytorch_metric_learning.__version__}')"
    )],
    capture_output=True, text=True,
)
print(verify.stdout.strip())
if verify.returncode != 0:
    print("VERIFY FAILED:")
    print(verify.stderr)
    raise RuntimeError("import check failed -- see stderr above")

# %% --- warm-start note --------------------------------------------------
# This run DOES warm-start: a shipped (1.0,0.75)-anchor FP32 best.pth is discovered by
# glob below (WARMSTART_PATH) and loaded via --exp-load-weights-from. (No from-scratch.)


# %% --- Verify torch sees the GPU ----------------------------------------
import torch
print(f"torch: {torch.__version__}")
print(f"cuda available: {torch.cuda.is_available()}")
print(f"device count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"device 0: {torch.cuda.get_device_name(0)}")
    print(f"  memory: {torch.cuda.get_device_properties(0).total_memory // 1024 // 1024} MB")

# %% --- Run training ------------------------------------------------------
# We override --epochs and --batch-size here. The training script handles
# its own GPU detection (train.py picks up cuda automatically).

import os
os.chdir(str(TRAIN_DIR))

# LR schedule: start at --lr (1e-3), then DIVIDE BY 1.4 every 5 FULL EPOCHS
# (StepLR step_size=5, gamma=1/1.4=0.714286). distiller steps LR schedulers in
# on_epoch_end ONLY (policy.py LRPolicy), so step_size is in EPOCHS, not batches.
_STEP_LR_YAML = """---
lr_schedulers:
  step_div14:
    class: StepLR
    step_size: 5
    gamma: 0.7142857142857143

policies:
  - lr_scheduler:
      instance_name: step_div14
    starting_epoch: 0
    ending_epoch: 30
    frequency: 1
"""
_step_lr_path = TRAIN_DIR / "policies" / "step_div14_lr.yaml"
_step_lr_path.write_text(_STEP_LR_YAML)
print(f"Wrote StepLR (/1.4 every 5 epochs) policy -> {_step_lr_path}")

# ===== Anchors: KEEP the model default (1.0, 0.75) -- DO NOT patch =====
# Every shipped 640gray checkpoint (FP32 67/37/23, FP32-cont 68.5/40/25.3, QAT) was
# trained with (1.0, 0.75) priors; the warm-start loc head regresses offsets relative to
# them. The (0.75,0.48) re-tune was tried and reverted (no mAP gain). Patching the
# anchors here would silently corrupt the warm-start geometry, so we intentionally leave
# the model file at its (1.0, 0.75) default. (Teacher re-encodes into these same priors
# via create_prior_boxes(), so student + teacher stay consistent.)
print("Anchors: keeping model default (1.0, 0.75) to match the warm-start checkpoint.")

# %% --- Build 640x480 GRAYSCALE data (folds the local prep step into the notebook) ---
# Produces datasets/widerface at 640x480 single-channel grayscale (the model input)
# by resizing NATIVE WIDER_FACE directly (1 bilinear resize -> grayscale), via the
# bundled prepare_wider_direct.py. Source priority:
#   1. datasets/widerface already 640x480 grayscale  -> skip (idempotent)
#   2. extracted native (WIDER_train/ + WIDER_val/ + wider_face_split/) in the
#      bundle or any attached /kaggle/input dataset
#   3. native zips (WIDER_train.zip / WIDER_val.zip / wider_face_split.zip) -> unzip
# So you attach EITHER the bundle (which carries the native zips) OR a separate
# native WIDER_FACE Kaggle dataset -- the notebook finds it and preps on Kaggle.
import glob as _g, zipfile as _zip
from PIL import Image as _PILImage

_WF_DIR = TRAIN_DIR / "datasets" / "widerface"
_NATIVE_ZIPS = {"WIDER_train.zip", "WIDER_val.zip", "wider_face_split.zip"}
# Where to search: the bundle mirror, the raw inputs, and the working dir.
_SEARCH_ROOTS = [p for p in (TRAIN_DIR, Path("/kaggle/input"), WORK) if Path(p).exists()]

def _is_prepped_1024rgb(d):
    # Hi-res KD ships 1024x768 RGB; the dual-view loader derives the 640 gray student
    # AND the 1024 RGB teacher from it. (640 gray would destroy the teacher's res/colour.)
    imgs = _g.glob(str(d / "val" / "images" / "*.jpg"))
    if not imgs:
        return False
    im = _PILImage.open(sorted(imgs)[0])
    return im.size == (1024, 768) and im.mode == "RGB"

def _rglob_all(pattern, want_dir):
    """All paths matching `pattern` under every search root (dir or file)."""
    out = []
    for base in _SEARCH_ROOTS:
        for h in Path(base).rglob(pattern):
            if (h.is_dir() if want_dir else h.is_file()):
                out.append(h)
    return out

def _dir_with_images(name):
    # a dir named `name` that actually has an images/ child (handles ANY nesting
    # depth: .../WIDER_train/images OR .../WIDER_train/WIDER_train/images)
    for d in _rglob_all(name, want_dir=True):
        if (d / "images").is_dir():
            return d
    return None

def _split_dir():
    # the dir holding BOTH bbx_gt.txt files (train + val)
    for t in _rglob_all("wider_face_train_bbx_gt.txt", want_dir=False):
        if (t.parent / "wider_face_val_bbx_gt.txt").exists():
            return t.parent
    return None

def _extract_native_zips():
    found = {}
    for z in _rglob_all("*.zip", want_dir=False):
        if z.name in _NATIVE_ZIPS:
            found.setdefault(z.name, z)
    if not found:
        return False
    dest = WORK / "wider_native_unz"; dest.mkdir(exist_ok=True)
    for name, z in found.items():
        print(f"  unzipping {name} -> {dest} ...", flush=True)
        with _zip.ZipFile(z) as zf:
            zf.extractall(dest)
    return True

def _build_native_root():
    """Locate WIDER_train / WIDER_val (by images/ child) + the split dir (by the
    2 bbx txts), wherever Kaggle scattered them, and symlink into ONE clean root
    that prepare_wider_direct.py understands. Extracts the native zips if needed."""
    wt, wv, sp = _dir_with_images("WIDER_train"), _dir_with_images("WIDER_val"), _split_dir()
    if not (wt and wv and sp):
        if _extract_native_zips():
            wt = wt or _dir_with_images("WIDER_train")
            wv = wv or _dir_with_images("WIDER_val")
            sp = sp or _split_dir()
    if not (wt and wv and sp):
        return None, (wt, wv, sp)
    root = WORK / "wider_root"; root.mkdir(exist_ok=True)
    for nm, src in (("WIDER_train", wt), ("WIDER_val", wv), ("wider_face_split", sp)):
        dst = root / nm
        if dst.is_symlink() or dst.exists():
            try: dst.unlink()
            except IsADirectoryError: shutil.rmtree(dst)
        try:
            dst.symlink_to(src, target_is_directory=True)
        except Exception:
            shutil.copytree(src, dst)
    return root, (wt, wv, sp)

def _diag():
    print("[prep][diag] search roots:", [str(p) for p in _SEARCH_ROOTS])
    for tag in ("wider_native_src", "WIDER_train", "WIDER_val", "wider_face_split"):
        hits = _rglob_all(tag, want_dir=True)[:4]
        print(f"[prep][diag] dirs named {tag!r}: {[str(h) for h in hits] or 'NONE'}")
    zips = [str(z) for z in _rglob_all("*.zip", want_dir=False) if z.name in _NATIVE_ZIPS][:6]
    print(f"[prep][diag] native zips: {zips or 'NONE'}")

if _is_prepped_1024rgb(_WF_DIR):
    print("[prep] datasets/widerface already 1024x768 RGB -- skipping prep.")
else:
    print("[prep] building 1024x768 RGB data from native WIDER_FACE ...", flush=True)
    _nat, _pieces = _build_native_root()
    if _nat is None:
        _diag()
        raise FileNotFoundError(
            "Native WIDER_FACE not found. Need WIDER_train/images, WIDER_val/images, "
            "and wider_face_split/wider_face_{train,val}_bbx_gt.txt (extracted or as the "
            f"3 zips). Located so far: WIDER_train={_pieces[0]}, WIDER_val={_pieces[1]}, "
            f"split={_pieces[2]}. See [prep][diag] above.")
    print(f"[prep] native root: {_nat}  (train={_pieces[0]}, val={_pieces[1]}, split={_pieces[2]})",
          flush=True)
    # 1024x768 RGB (NO grayscale): the dual-view loader downscales to 640 gray for the
    # student at runtime and feeds the full 1024 RGB to the teacher.
    _env = {**os.environ, "WIDER_IMG_W": "1024", "WIDER_IMG_H": "768",
            "WIDER_GRAY": "0", "WIDER_OUT": "datasets/widerface",
            "WIDER_NATIVE_ROOT": str(_nat)}
    _pr = subprocess.run([sys.executable, "prepare_wider_direct.py"],
                         cwd=str(TRAIN_DIR), env=_env)
    if _pr.returncode != 0 or not _is_prepped_1024rgb(_WF_DIR):
        raise RuntimeError("1024x768 RGB prep failed -- see output above")
    print("[prep] done: datasets/widerface at 1024x768 RGB.")

# ===== Per-epoch SAMPLE-PREDICTION gallery: 5 passing + 5 failing =====
# After each epoch (on the "Saving checkpoint" line) the notebook loads the just
# saved checkpoint, runs the model on a FIXED set of val images, ranks them by
# per-image recall (IoU>=0.5 & score>=0.3), and shows the 5 best (passing) and 5
# worst (failing) with GT (green) + prediction (red, with score). CPU inference
# so it doesn't contend with the training subprocess on GPU 0.
import glob as _glob
import torch as _t
import matplotlib.pyplot as _plt
import matplotlib.patches as _patches
import importlib.util as _ilu
try:
    if str(TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(TRAIN_DIR))   # so notebook process can import repo modules
    from torchvision.ops import box_iou as _box_iou
    import ai8x as _ai8x, devices as _devmod
    from datasets.widerface import WiderFaceSSD640Gray as _WF
    _ai8x.set_device(_devmod.device("MAX78000"), simulate=False, round_avg=False, verbose=False)
    _mspec = _ilu.spec_from_file_location("_vizmodel", str(TRAIN_DIR / "models" / "ai85net-tinierssd-face-640gray.py"))
    _mmod = _ilu.module_from_spec(_mspec); _mspec.loader.exec_module(_mmod)
    _viz_model = _mmod.ai85tinierssdface640(
        num_classes=2, num_channels=1, dimensions=(480, 640), bias=True,
        weight_bits=None, bias_bits=None, quantize_activation=False, device="cpu").to("cpu").eval()
    _viz_valds = _WF(root=str(TRAIN_DIR / "datasets" / "widerface"), split="val", min_face_h=0.0)
    _VIZ_CANDS = []
    for _i in range(min(400, len(_viz_valds))):
        _im, (_bx, _lb) = _viz_valds[_i]
        if 1 <= len(_bx) <= 12:
            _VIZ_CANDS.append((_im, _bx))
        if len(_VIZ_CANDS) >= 30:
            break
    _VIZ_DIR = "/kaggle/working/epoch_samples"; os.makedirs(_VIZ_DIR, exist_ok=True)
    print(f"[sample-viz] {len(_VIZ_CANDS)} candidate val images selected; "
          f"galleries -> {_VIZ_DIR}/")
    _VIZ_OK = True
except Exception as _e:
    print(f"[sample-viz] disabled (setup failed): {_e}")
    _VIZ_OK = False

def _viz_epoch(ep):
    if not _VIZ_OK or not _VIZ_CANDS:
        return
    _cps = sorted(_glob.glob("/kaggle/working/logs/**/checkpoint.pth.tar", recursive=True),
                  key=os.path.getmtime)
    if not _cps:
        return
    _ck = _t.load(_cps[-1], map_location="cpu", weights_only=False)
    _sd = {k.replace("module.", "", 1): v for k, v in _ck["state_dict"].items()}
    _viz_model.load_state_dict(_sd, strict=False); _viz_model.eval()
    _rows = []
    with _t.no_grad():
        for _im, _gt in _VIZ_CANDS:
            _locs, _scr = _viz_model(_im.unsqueeze(0))
            _db, _dl, _ds = _viz_model.detect_objects(_locs, _scr, min_score=0.05,
                                                      max_overlap=0.4, top_k=200)
            _db, _dl, _ds = _db[0], _dl[0], _ds[0]
            _keep = (_dl != 0) & (_ds >= 0.30)
            _pb, _psc = _db[_keep], _ds[_keep]
            if len(_gt) and len(_pb):
                _matched = int((_box_iou(_gt, _pb).max(dim=1).values >= 0.5).sum())
            else:
                _matched = 0
            _recall = _matched / max(len(_gt), 1)
            _nfp = max(len(_pb) - _matched, 0)
            _rows.append((_recall - 0.02 * min(_nfp, 10), _recall, _im, _gt, _pb, _psc))
    _rows.sort(key=lambda r: r[0])
    _fails, _passes = _rows[:5], _rows[-5:][::-1]
    _fig, _axes = _plt.subplots(2, 5, figsize=(15, 7))
    for _col in range(5):
        for _r, (_tag, _sel) in enumerate([("PASS", _passes), ("FAIL", _fails)]):
            _ax = _axes[_r, _col]; _ax.set_xticks([]); _ax.set_yticks([])
            if _col < len(_sel):
                _, _rc, _im, _gt, _pb, _psc = _sel[_col]
                _H, _W = _im.shape[1], _im.shape[2]
                _ax.imshow(_im.permute(1, 2, 0).clamp(0, 1).numpy())
                for _x1, _y1, _x2, _y2 in _gt.tolist():
                    _ax.add_patch(_patches.Rectangle((_x1*_W, _y1*_H), (_x2-_x1)*_W, (_y2-_y1)*_H,
                                  fill=False, edgecolor="lime", lw=1.0))
                for (_x1, _y1, _x2, _y2), _s in zip(_pb.tolist(), _psc.tolist()):
                    _ax.add_patch(_patches.Rectangle((_x1*_W, _y1*_H), (_x2-_x1)*_W, (_y2-_y1)*_H,
                                  fill=False, edgecolor="red", lw=1.2))
                    _ax.text(_x1*_W, max(0, _y1*_H-2), f"{_s:.2f}", color="red", fontsize=5,
                             bbox=dict(boxstyle="square,pad=0", fc="white", ec="none", alpha=0.6))
                _ax.set_title(f"{_tag} recall={_rc:.2f} gt={len(_gt)} pred={len(_pb)}",
                              fontsize=7, color=("green" if _tag == "PASS" else "darkred"))
    _fig.suptitle(f"Epoch {ep}: TOP=5 passing (best recall), BOTTOM=5 failing (worst). "
                  f"green=GT, red=pred(score>=0.3)", fontsize=10)
    _fig.tight_layout(rect=[0, 0, 1, 0.96])
    _fig.savefig(f"{_VIZ_DIR}/epoch_{ep:02d}.png", dpi=100)
    display(_fig); _plt.close(_fig)

# Hi-res RGB-teacher KD of the 640gray student (ai85tinierssdface640), warm-started from
# a (1.0,0.75) FP32 best.pth. Dual-view loader: student 640 gray + teacher 1024 RGB.
#   - lr 5e-4, /1.4 every 5 epochs (StepLR); 30 ep FP32; QAT is a separate later run.
# ===== Adapt the bundled RetinaFace teacher for the 640gray student (idempotent) =====
# Adds retinaface_resnet50_640gray / _mbnet025_640gray factories + 1-channel input
# handling + 640gray prior loader to the bundled (possibly older) wrapper, so no
# 1.8GB re-bundle is needed. No-op if the bundle already has the 640gray factory.
def _patch_retinaface_640gray():
    fp = TRAIN_DIR / "models" / "retinaface_teacher.py"
    if not fp.exists():
        raise RuntimeError(f"{fp} missing -- the bundle must include models/retinaface_teacher.py")
    src = fp.read_text()
    if "retinaface_resnet50_640gray" in src:
        print("  retinaface 640gray adaptation already present"); return
    # (a) 640gray prior loader
    src = src.replace(
        "    priors = mod.TinierSSDFaceV2.create_prior_boxes(device=device)\n    return priors.to(device)",
        "    priors = mod.TinierSSDFaceV2.create_prior_boxes(device=device)\n    return priors.to(device)\n\n"
        "def _load_640gray_student_priors(device=\"cpu\"):\n"
        "    import importlib.util\n"
        "    here = os.path.dirname(os.path.abspath(__file__))\n"
        "    path = os.path.join(here, \"ai85net-tinierssd-face-640gray.py\")\n"
        "    spec = importlib.util.spec_from_file_location(\"_kd_student_640gray\", path)\n"
        "    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "    return mod.TinierSSDFace640.create_prior_boxes(device=device).to(device)", 1)
    # (b) __init__ prior selection
    src = src.replace(
        "        if student_version == \"v2\":\n"
        "            _student_priors = _load_v2_student_priors()\n"
        "        else:\n"
        "            _student_priors = _build_student_priors_cxcy()",
        "        if student_version == \"640gray\":\n"
        "            _student_priors = _load_640gray_student_priors()\n"
        "        elif student_version == \"v2\":\n"
        "            _student_priors = _load_v2_student_priors()\n"
        "        else:\n"
        "            _student_priors = _build_student_priors_cxcy()", 1)
    # (c) forward: 1ch -> 3ch
    src = src.replace(
        "        x = F.interpolate(images, size=(self.teacher_h, self.teacher_w),\n"
        "                          mode=\"bilinear\", align_corners=False)",
        "        if images.size(1) == 1:\n"
        "            images = images.repeat(1, 3, 1, 1)\n"
        "        x = F.interpolate(images, size=(self.teacher_h, self.teacher_w),\n"
        "                          mode=\"bilinear\", align_corners=False)", 1)
    # (d) factories + registry
    src = src.replace(
        "models = [\n"
        "    {\"name\": \"retinaface_mbnet025\", \"min_input\": 1, \"dim\": 2},",
        "def retinaface_resnet50_640gray(pretrained=False, **kwargs):\n"
        "    kwargs.setdefault(\"num_classes\", 2); kwargs.setdefault(\"dimensions\", (640, 480))\n"
        "    return RetinaFaceTeacher(backbone=\"resnet50\", student_version=\"640gray\", **kwargs)\n\n"
        "def retinaface_mbnet025_640gray(pretrained=False, **kwargs):\n"
        "    kwargs.setdefault(\"num_classes\", 2); kwargs.setdefault(\"dimensions\", (640, 480))\n"
        "    return RetinaFaceTeacher(backbone=\"mobile0.25\", student_version=\"640gray\", **kwargs)\n\n"
        "models = [\n"
        "    {\"name\": \"retinaface_resnet50_640gray\", \"min_input\": 1, \"dim\": 2},\n"
        "    {\"name\": \"retinaface_mbnet025_640gray\", \"min_input\": 1, \"dim\": 2},\n"
        "    {\"name\": \"retinaface_mbnet025\", \"min_input\": 1, \"dim\": 2},", 1)
    fp.write_text(src)
    print("  patched retinaface_teacher.py with 640gray factories + 1ch input")

# The re-bundled repo retinaface_teacher.py already ships the hi-res factory
# (retinaface_resnet50_640rgbhi) + the dual-view stash forward, so the legacy 640gray
# injection is a no-op here (idempotent: it detects the existing factory and returns).
print("Checking RetinaFace teacher (hi-res factory should already be in the bundle) ...")
_patch_retinaface_640gray()

# ===== KD teacher setup =====
import glob as _kdglob
# HI-RES RGB teacher factories (consume the 1024x768 RGB view via the train.py stash).
KD_TEACHER_NAME = {"resnet50": "retinaface_resnet50_640rgbhi",
                   "mobile0.25": "retinaface_mbnet025_640rgbhi"}[TEACHER_BACKBONE]
print(f"[KD] backbone={TEACHER_BACKBONE} -> --kd-teacher {KD_TEACHER_NAME}")

_rf_pkg = TRAIN_DIR / "models" / "retinaface"
if not (_rf_pkg / "models" / "retinaface.py").exists():
    raise RuntimeError(f"models/retinaface/ subpackage missing under {TRAIN_DIR}. The "
                       "640gray bundle must include models/retinaface/ (cp -r models/).")
print(f"[KD] retinaface subpackage present: {_rf_pkg}")

def _find_teacher_weights(backbone):
    if backbone == "resnet50":
        pats = ["*Resnet50_Final*.pth", "*resnet50*final*.pth", "*retinaface*resnet50*.pth", "*resnet50*.pth"]
    else:
        pats = ["*retinaface_mbnet025*.pth", "*mobilenet0.25_Final*.pth", "*mobilenet0.25*.pth", "*mbnet*.pth"]
    for root in ("/kaggle/input", str(TRAIN_DIR / "pretrained"), str(TRAIN_DIR)):
        for pat in pats:
            hits = _kdglob.glob(os.path.join(root, "**", pat), recursive=True)
            if hits:
                return sorted(hits, key=os.path.getsize, reverse=True)[0]
    return None

_tw = _find_teacher_weights(TEACHER_BACKBONE)
if _tw is None and TEACHER_BACKBONE == "resnet50" and TEACHER_GDOWN_ID:
    print(f"[KD] resnet50 weights not attached; gdown id={TEACHER_GDOWN_ID} ...")
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "gdown"], check=False)
    _dst = str(TRAIN_DIR / "pretrained" / "Resnet50_Final.pth")
    os.makedirs(os.path.dirname(_dst), exist_ok=True)
    subprocess.run([sys.executable, "-m", "gdown", "--id", TEACHER_GDOWN_ID, "-O", _dst], check=True)
    _tw = _dst if os.path.isfile(_dst) else None
if _tw is None:
    raise FileNotFoundError(
        f"No RetinaFace {TEACHER_BACKBONE} weights under /kaggle/input. Attach a dataset with "
        f"{'Resnet50_Final.pth' if TEACHER_BACKBONE=='resnet50' else 'mobilenet0.25_Final.pth'} "
        f"or set TEACHER_GDOWN_ID.")
os.environ["RETINAFACE_WEIGHTS"] = _tw
print(f"[KD] RETINAFACE_WEIGHTS = {_tw}  ({os.path.getsize(_tw)//1024//1024} MB)")

# ===== Warm-start: find the FP32 best.pth (no restamp -- FP32 KD, qat off) =====
_kdcands = []
for _p in ("best.pth.tar","best.pth","*.pth.tar","*.pth"):
    _kdcands += _kdglob.glob(f"/kaggle/input/**/{_p}", recursive=True)
_kdcands = [c for c in _kdcands if "Resnet50" not in c and "mobilenet" not in c.lower() and "mbnet" not in c.lower()]
_seen=set(); _kdcands=[c for c in _kdcands if not (c in _seen or _seen.add(c))]
if not _kdcands:
    raise FileNotFoundError("No student FP32 best.pth under /kaggle/input -- attach the checkpoint dataset.")
WARMSTART_PATH = next((c for c in _kdcands if Path(c).name.startswith("best.")), _kdcands[0])
print(f"[KD] student warm-start: {WARMSTART_PATH}")

training_args = [
    sys.executable, "train.py",
    "--deterministic",
    "--print-freq", "50",
    "--epochs", "30",   # KD fine-tune from FP32 warm-start
    "--optimizer", "Adam",
    "--lr", "5e-4",                 # KD fine-tune (warm-start); StepLR /1.4 every 5 epochs
    "--wd", "0",                    # VARIANT H: NO weight decay
    "--compress", f"{TRAIN_DIR}/policies/step_div14_lr.yaml",  # /1.4 every 5 epochs
    # NO --head-lr-mult (uniform LR)
    "--model", "ai85tinierssdface640",
    "--use-bias",
    # DUAL-VIEW loader: student 640 gray + teacher 1024 RGB from one augmented frame.
    "--dataset", "widerface_dualkd_640gray",
    "--data", f"{TRAIN_DIR}/datasets",
    "--device", "MAX78000",
    "--obj-detection",
    "--obj-detection-params",
    f"{TRAIN_DIR}/parameters/obj_detection_params_facedet_rebaseline.yaml",
    "--batch-size", "4",    # hi-res KD: resnet50 teacher fwd @1024x768 every step; raise if VRAM allows
    "--workers", "4",
    "--gpus", "0",
    "--qat-policy", "None",   # FP32 KD; QAT is a separate later run
    "--exp-load-weights-from", WARMSTART_PATH,   # warm-start from FP32 best.pth
    "--kd-teacher", KD_TEACHER_NAME,
    "--kd-temp", str(KD_TEMP),
    "--kd-distill-wt", str(KD_DISTILL_WT),
    "--kd-student-wt", str(KD_STUDENT_WT),
    "--kd-teacher-wt", "0",
    "--kd-start-epoch", "0",
    # MUST be 0 for the dual-view loader: a >0 split builds the validation loader from
    # the TRAIN (dual) dataset, yielding (student,teacher) tuples that _validate() does
    # NOT split -> 'tuple has no attribute to' crash. Split 0 validates on the on-disk
    # val set (plain single-tensor WiderFaceSSD640Gray) instead -- correct held-out eval.
    "--validation-split", "0",
    # Keep torch.compile off (ai8x.apply_scales walks the FX graph; compiled
    # nodes lack meta['nn_module_stack']).
    "--compiler-mode", "none",
    "--out-dir", "/kaggle/working/logs",
]

print(f"KD: ai85tinierssdface640 (640gray) warm-started from {Path(WARMSTART_PATH).name} "
      f"+ distilled from {KD_TEACHER_NAME} (1024x768 RGB teacher)")

print("Launching training...")
print(" ".join(training_args))
print()

# Run training and LIVE-PLOT train loss / val loss / val mAP by parsing the
# train.py stdout stream. Plots update each epoch (and mid-epoch for train loss);
# also saved to /kaggle/working so they persist in a committed run.
import subprocess, re, csv
from collections import deque
import matplotlib.pyplot as plt
from IPython.display import clear_output, display

_re_train = re.compile(r"Epoch:\s*\[(\d+)\]\[\s*(\d+)/\s*(\d+)\]\s+Overall Loss\s+([\d.]+)")
_re_val   = re.compile(r"==>\s*mAP:\s*([\d.]+)\s+Loss:\s*([\d.]+)")

tr_x, tr_loss = [], []                 # fractional-epoch, train loss
va_x, va_loss, va_map = [], [], []     # epoch, val loss, val mAP (pooled, unreliable)
recent = deque(maxlen=18)
CURVES_PNG  = "/kaggle/working/training_curves.png"
METRICS_CSV = "/kaggle/working/metrics.csv"

def _redraw():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    if tr_loss: ax1.plot(tr_x, tr_loss, lw=0.8, alpha=0.7, label="train loss")
    if va_loss: ax1.plot(va_x, va_loss, "o-", ms=3, label="val loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss"); ax1.grid(alpha=0.3)
    ax1.legend(); ax1.set_title("Loss (train + val)")
    if va_map:
        ax2.plot(va_x, va_map, "o-", ms=3, color="tab:green")
        ax2.set_title(f"in-train val mAP (pooled all-faces -- UNRELIABLE, "
                      f"NOT the 12.61%% metric; best={max(va_map):.4f})")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("mAP"); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(CURVES_PNG, dpi=110)
    clear_output(wait=True); display(fig); plt.close(fig)
    print("".join(recent), flush=True)   # tail of raw log under the plot

def _save_csv():
    with open(METRICS_CSV, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["epoch", "val_loss", "val_map"])
        for x, l, m in zip(va_x, va_loss, va_map): w.writerow([x, l, m])

# Pass RETINAFACE_WEIGHTS (teacher weights, set earlier) + the hi-res teacher knobs
# (sub-batch size for VRAM, size-floor for impossible targets) to the train subprocess.
_train_env = {**os.environ,
              "KD_TEACHER_CHUNK": KD_TEACHER_CHUNK,
              "KD_MIN_FACE_H": KD_MIN_FACE_H}
proc = subprocess.Popen(training_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        bufsize=1, universal_newlines=True, cwd=str(TRAIN_DIR),
                        env=_train_env)
_n = 0
for line in proc.stdout:
    recent.append(line)
    mt = _re_train.search(line)
    if mt:
        ep, it, tot = int(mt.group(1)), int(mt.group(2)), int(mt.group(3))
        tr_x.append(ep + it / max(tot, 1)); tr_loss.append(float(mt.group(4)))
    mv = _re_val.search(line)
    if mv:
        va_map.append(float(mv.group(1))); va_loss.append(float(mv.group(2)))
        va_x.append(len(va_map) - 1)
        _redraw(); _save_csv()              # once per epoch
    if "Saving checkpoint to:" in line:   # epoch just saved -> show pass/fail gallery
        try:
            _viz_epoch(len(va_map) - 1 if va_map else 0)
        except Exception as _ve:
            print(f"[sample-viz] skipped epoch: {_ve}", flush=True)
    else:
        _n += 1
        if _n % 15 == 0: _redraw()          # mid-epoch refresh for live train loss
proc.wait()
_redraw(); _save_csv()
print(f"\nTraining exit code: {proc.returncode}")
print(f"Curves -> {CURVES_PNG} ; metrics -> {METRICS_CSV}")

# %% --- Show where to find the best checkpoint ---------------------------
import glob
# FP32-only re-baseline -> only best.pth.tar is produced. (qat_best.pth.tar
# appears only when --qat-policy is a real policy.) List both for robustness.
ckpts = sorted(
    glob.glob("/kaggle/working/logs/**/qat_best.pth.tar", recursive=True)
    + glob.glob("/kaggle/working/logs/**/best.pth.tar", recursive=True),
    key=os.path.getmtime, reverse=True)
if ckpts:
    print("Best checkpoint(s):")
    for c in ckpts:
        mb = os.path.getsize(c) / 1024 / 1024
        print(f"  {mb:.1f} MB  {c}")
    print()
    print("Download via the Output panel (right sidebar) -> log folder -> *.pth.tar")
else:
    print("No best.pth.tar / qat_best.pth.tar found yet. "
          "Check /kaggle/working/logs/ for partial output.")

# %% --- AUTHORITATIVE eval (the only number we trust) --------------------
# The in-training _validate() mAP was unreliable (it pooled a whole batch into
# one mAP dict; patched above, but still treat as directional). The number we
# report is from eval_widerface_difficulty.py, the same script that produced
# v2's 13.22% Easy. Run it here so the real Easy/Medium/Hard mAP lands in the
# committed notebook log automatically -- no manual download/eval step, and it
# runs inside the session so it survives even if you forget the Output panel.
# This is an FP32 checkpoint, so pass --no-qat (keeps BN attached, no fusion).
# Bundle omits eval_widerface_difficulty.py -- write the embedded copy
# into the tree so the authoritative eval below can run.
EVAL_SCRIPT = r'''"""eval_widerface_difficulty.py — embedded by kaggle_eval_notebook.py"""
import argparse, importlib.util, os, sys
import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ai8x
import devices as dev_mod
import parse_qat_yaml
from datasets.widerface import WiderFaceSSD, WiderFaceSSD640Gray, collate_fn

_MODEL_FILES = {
    "v1": ("ai85net-tinierssd-face.py",    "ai85tinierssdface"),
    "v2": ("ai85net-tinierssd-face-v2.py", "ai85tinierssdfacev2"),
    "v3": ("ai85net-tinierssd-face-v3.py", "ai85tinierssdfacev3"),
    "640gray": ("ai85net-tinierssd-face-640gray.py", "ai85tinierssdface640"),
}

def _load_model_factory(variant):
    fname, factory_name = _MODEL_FILES[variant]
    path = os.path.join(SCRIPT_DIR, "models", fname)
    spec = importlib.util.spec_from_file_location(f"_facedet_model_{variant}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_facedet_model_{variant}"] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, factory_name)

QAT_POLICY_FILE = os.path.join(SCRIPT_DIR, "policies", "qat_policy_facedet.yaml")
NMS_PARAMS = {"max_overlap": 0.4, "top_k": 500}
EASY_MIN_H   = 0.05
MEDIUM_MIN_H = 0.02


def build_model(torch_device, variant):
    factory = _load_model_factory(variant)
    return factory(
        num_classes=2, num_channels=1, dimensions=(480, 640),
        bias=True, weight_bits=None, bias_bits=None,
        quantize_activation=False, device=str(torch_device),
    ).to(torch_device)


def load_checkpoint(model, ckpt_path, use_qat, torch_device):
    ckpt = torch.load(ckpt_path, map_location=lambda s, l: s, weights_only=False)
    epoch = ckpt.get("epoch", 0)
    qat_policy = parse_qat_yaml.parse(QAT_POLICY_FILE) if use_qat else {}

    if use_qat and epoch >= qat_policy.get("start_epoch", 1):
        ai8x.fuse_bn_layers(model)

    sd = {k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    missing, _ = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  [warn] missing keys: {missing[:5]} ...")

    if use_qat and epoch >= qat_policy.get("start_epoch", 1):
        ai8x.initiate_qat(model, qat_policy)

    ai8x.update_model(model)
    model.eval()
    print(f"  Loaded: epoch={epoch}")
    return model


def filter_gt_by_height(boxes_xyxy, labels, min_h):
    if len(boxes_xyxy) == 0:
        return boxes_xyxy, labels
    heights = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    mask = heights >= min_h
    return boxes_xyxy[mask], labels[mask]


def run_evaluation(model, data_loader, nms_score, torch_device, label):
    _map_kwargs = dict(box_format="xyxy", iou_type="bbox",
                       iou_thresholds=[0.5],
                       max_detection_thresholds=[1, 10, 500])
    calc_easy   = MeanAveragePrecision(**_map_kwargs).to(torch_device)
    calc_medium = MeanAveragePrecision(**_map_kwargs).to(torch_device)
    calc_hard   = MeanAveragePrecision(**_map_kwargs).to(torch_device)
    for c in (calc_easy, calc_medium, calc_hard):
        c.warn_on_many_detections = False

    total = len(data_loader.dataset)
    print(f"  Evaluating {label}: {total} images, nms_score={nms_score}")

    with torch.no_grad():
        for batch_idx, (imgs, targets) in enumerate(data_loader):
            imgs = imgs.to(torch_device)
            locs, scores = model(imgs)
            det_b, lbl_b, scr_b = model.detect_objects(
                locs, scores, min_score=nms_score, **NMS_PARAMS)
            for i, (gt_boxes, gt_labels) in enumerate(targets):
                gt_boxes_d  = gt_boxes.to(torch_device)
                gt_labels_d = (gt_labels - 1).to(torch_device)
                db = det_b[i].to(torch_device)
                dl = (lbl_b[i] - 1).to(torch_device)
                ds = scr_b[i].to(torch_device)
                fg = dl >= 0
                db, dl, ds = db[fg], dl[fg], ds[fg]
                pred = [{"boxes": db, "scores": ds, "labels": dl}]
                calc_hard.update(pred, [{"boxes": gt_boxes_d, "labels": gt_labels_d}])
                mb, ml = filter_gt_by_height(gt_boxes_d, gt_labels_d, MEDIUM_MIN_H)
                calc_medium.update(pred, [{"boxes": mb, "labels": ml}])
                eb, el = filter_gt_by_height(gt_boxes_d, gt_labels_d, EASY_MIN_H)
                calc_easy.update(pred, [{"boxes": eb, "labels": el}])
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(data_loader):
                done = min((batch_idx + 1) * data_loader.batch_size, total)
                print(f"    {done}/{total}", flush=True)

    return (calc_easy.compute()["map_50"].item(),
            calc_medium.compute()["map_50"].item(),
            calc_hard.compute()["map_50"].item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="datasets")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--nms-score", type=float, default=0.05)
    p.add_argument("--device", default="MAX78000",
                   choices=["MAX78000", "MAX78002", "cpu"])
    p.add_argument("--no-qat", action="store_true")
    p.add_argument("--label", default=None)
    p.add_argument("--model", default="v1", choices=["v1", "v2", "v3", "640gray"])
    args = p.parse_args()

    if args.device != "cpu":
        dev_num = dev_mod.device(args.device)
        ai8x.set_device(dev_num, simulate=False, round_avg=False, verbose=True)
    torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Torch device: {torch_device}")

    print(f"\n=== Model setup (variant={args.model}) ===")
    model = build_model(torch_device, variant=args.model)
    model = load_checkpoint(model, args.checkpoint,
                            use_qat=not args.no_qat,
                            torch_device=torch_device)

    val_root = os.path.join(args.data, "widerface")
    val_ds = WiderFaceSSD640Gray(root=val_root, split="val", min_face_h=0.0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=2,
                            collate_fn=collate_fn)

    label = args.label or os.path.basename(args.checkpoint)
    easy, medium, hard = run_evaluation(
        model, val_loader, args.nms_score, torch_device, label)

    sep = "=" * 58
    print(f"\n{sep}\n  WiderFace mAP@0.5 -- {label}\n{sep}")
    print(f"  Easy   (h >= {EASY_MIN_H:.2f}):  {easy   * 100:6.2f} %")
    print(f"  Medium (h >= {MEDIUM_MIN_H:.2f}):  {medium * 100:6.2f} %")
    print(f"  Hard   (all faces):  {hard   * 100:6.2f} %\n{sep}")
    print(f"RESULT:{easy:.6f},{medium:.6f},{hard:.6f}")


if __name__ == "__main__":
    main()
'''
(TRAIN_DIR / "eval_widerface_difficulty.py").write_text(EVAL_SCRIPT)
print("Wrote embedded eval script ->", TRAIN_DIR / "eval_widerface_difficulty.py")

if ckpts:
    best_ckpt = next((c for c in ckpts if c.endswith("best.pth.tar")
                      and "qat_best" not in c), ckpts[0])
    eval_cmd = [
        sys.executable, "eval_widerface_difficulty.py",
        "--checkpoint", best_ckpt,
        "--model", "640gray",
        "--data", f"{TRAIN_DIR}/datasets",
        "--device", "MAX78000",
        "--no-qat",                 # FP32 checkpoint: BN not fused
        "--nms-score", "0.05",
        "--label", f"facedet640gray_KDhires_{TEACHER_BACKBONE}_fp32",
    ]
    print("\n=== Authoritative WiderFace eval (Easy/Medium/Hard mAP@0.5) ===")
    print(" ".join(eval_cmd), flush=True)
    _ep = subprocess.Popen(eval_cmd, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, bufsize=1,
                           universal_newlines=True, cwd=str(TRAIN_DIR))
    for line in _ep.stdout:
        print(line, end="", flush=True)
    _ep.wait()
    print(f"\nEval exit code: {_ep.returncode}")
    print("\nCompare to v2 baseline (224 RGB): Easy 13.22% / Medium 6.31% / Hard 4.15%.")
    print("NOTE: Easy/Medium buckets use NORMALIZED height, so 640 buckets differ in px;\n"
          "      the threshold-free Hard (all faces) mAP is the honest cross-res comparison.")
else:
    print("Skipping authoritative eval -- no checkpoint found.")
