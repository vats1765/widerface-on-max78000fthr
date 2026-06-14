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
# EResFD-lite32 training run -- LANDSCAPE 224x160 (flipped from portrait 2026-06-06).
# ai85eresfdlite32 is the 32-channel
# standard-conv FPN face detector that ai8xize.py CONFIRMED synthesizes on
# MAX78000 (busiest proc ~300/768, data mem 0x7b00/0x8000, 31 layers). This
# trains it FROM SCRATCH on WiderFace (FP32 0-49 + QAT 50-99 -> deployable) to
# see if ~160K params / 32ch can beat v2's 13.20/6.30/4.12.
#   - INPUT LANDSCAPE 224x160 (W=224,H=160): use --dataset widerface_aug_eresfd (the model's
#     FPN needs W=160 for clean 2x upsampling; 224x168 -> W=42 fmaps -> crash).
#   - Same recipe v2 used: mosaic aug + PLAIN CE (focal OFF, its path is buggy) +
#     cosine LR. From scratch (new arch, no transferable weights).
#
# Running under the 3rd Kaggle account `vatsalpro`: upload the REBUILT bundle
# (prepare_upload.sh -- model/dataset/eval files changed) as a vatsalpro dataset
# and set DATASET_SLUG to match. No warm-start/teacher dataset needed.
DATASET_SLUG = "vatsalpro/widerface-eresfd"   # <- set to your vatsalpro bundle slug
# Warm-start disabled (from scratch). The discovery block below is a no-op.
WARMSTART_DATASET_SLUG = ""
WARMSTART_CKPT_NAME    = None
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
            if f == "ai8x_kaggle_bundle.tar.gz" and tarball is None:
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

# Pin torch/torchvision/torchaudio to Kaggle's PRE-INSTALLED GPU builds via a pip
# constraints file, so a transitive dep (e.g. pretrainedmodels) can't reinstall a
# CPU/mismatched-CUDA wheel over them -- that is the cause of the runtime
# 'CUDA error: no kernel image is available for execution on the device' crash.
import importlib.metadata as _ilmd
_pins = []
for _p in ("torch", "torchvision", "torchaudio"):
    try:
        _pins.append(f"{_p}=={_ilmd.version(_p)}")
    except Exception:
        pass
TORCH_CONSTRAINTS = WORK / "torch_constraints.txt"
TORCH_CONSTRAINTS.write_text("\n".join(_pins) + "\n")
print("Pinning Kaggle GPU torch build (no reinstall allowed):", _pins)

r = subprocess.run(
    [sys.executable, "-m", "pip", "install",
     "--quiet", "--no-warn-conflicts", "-c", str(TORCH_CONSTRAINTS), *pkgs],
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
     "--quiet", "--no-warn-conflicts", "-c", str(TORCH_CONSTRAINTS), *DISTILLER_EXTRA_DEPS],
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
    # Idempotent / already-fixed detection. The per-image rewrite may already be
    # present in the bundled train.py (it was fixed at source), with either this
    # patch's comment OR the source-edit's comment -- both contain this loop line.
    if "for img_i in range(len(target[0]))" in src:
        print(f"  _validate per-image mAP fix already present in {fp}; skipping.")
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

# %% --- Warm-start checkpoint discovery ----------------------------------
# Locate v2's FP32-best checkpoint (uploaded as a separate Kaggle dataset) so we
# can warm-start v3's backbone from it via --exp-load-weights-from. The tolerant
# lean-load patch (above) copies only backbone tensors matching v3 by name+shape
# and leaves v3's renamed heads (loc_A/cl_A...) at random init. NO epoch
# fast-forward and NO QAT here -- this is a pure FP32 warm-started run from
# epoch 0. Skipped (random init) if WARMSTART_CKPT_NAME is None.
WARMSTART_CKPT_PATH = None
if WARMSTART_CKPT_NAME:
    found = None
    for dp, _dns, fns in os.walk("/kaggle/input"):
        if WARMSTART_CKPT_NAME in fns:
            found = Path(dp) / WARMSTART_CKPT_NAME
            break
    if found is None:
        raise FileNotFoundError(
            f"Could not find {WARMSTART_CKPT_NAME!r} anywhere under /kaggle/input. "
            f"Upload v2's FP32 best as a Kaggle Dataset (slug expected: "
            f"{WARMSTART_DATASET_SLUG!r}) and attach it, or set "
            f"WARMSTART_CKPT_NAME = None to train from random init.")
    import torch as _torch
    _ckpt = _torch.load(str(found), map_location="cpu", weights_only=False)
    _sd = _ckpt.get("state_dict", _ckpt)
    print(f"Warm-start source: {found}")
    print(f"  arch={_ckpt.get('arch')} epoch={_ckpt.get('epoch')} n_tensors={len(_sd)}")
    if _ckpt.get("arch") not in (None, "ai85tinierssdfacev2"):
        print(f"  WARNING: expected arch 'ai85tinierssdfacev2' for a v2 backbone "
              f"warm-start; got {_ckpt.get('arch')!r}. Watch the matched-tensor "
              f"count printed by the lean-load below.")
    # Remap v2 -> v3 backbone module names BEFORE the (name+shape) lean-load.
    # v3 folded v2's separate `aux_convs.*` extra-feature layers (conv12_1/
    # conv12_2) into the backbone as `base.*` (identical shapes). Without this
    # rename those two TRAINED layers would silently stay at random init.
    # Verified locally by kaggle_setup/check_warmstart.py: with the remap,
    # 129/129 backbone tensors transfer and only the 88 detection-head tensors
    # (loc_A/cl_A...) stay at init.
    _REMAP = [("aux_convs.", "base.")]
    def _remap(k):
        for _o, _n in _REMAP:
            if k.startswith(_o):
                return _n + k[len(_o):]
        return k
    _n_remapped = sum(1 for k in _sd if any(k.startswith(o) for o, _ in _REMAP))
    _ckpt["state_dict"] = {_remap(k): v for k, v in _sd.items()}
    WARMSTART_CKPT_PATH = str(WORK / "v2_warmstart_remapped.pth.tar")
    _torch.save(_ckpt, WARMSTART_CKPT_PATH)
    print(f"  remapped {_n_remapped} aux_convs.* -> base.* tensors; "
          f"wrote {WARMSTART_CKPT_PATH}")
    del _ckpt, _sd, _torch

# %% --- Verify torch sees the GPU + can actually RUN a kernel -------------
import torch
print(f"torch: {torch.__version__}  (cuda build: {torch.version.cuda})")
print(f"cuda available: {torch.cuda.is_available()}")
print(f"device count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"device 0: {torch.cuda.get_device_name(0)}  "
          f"(sm_{''.join(map(str, torch.cuda.get_device_capability(0)))})")
    print(f"  memory: {torch.cuda.get_device_properties(0).total_memory // 1024 // 1024} MB")
    # Real kernel test: catches 'no kernel image for device' (torch/GPU arch
    # mismatch, e.g. a transitive pip reinstall clobbering Kaggle's GPU torch)
    # HERE in 1 sec, instead of 5 min into setup at the first model op.
    try:
        _t = (torch.ones(8, device="cuda") * 2).sum().item()
        assert _t == 16.0
        print("  GPU kernel self-test: OK")
    except Exception as e:
        raise RuntimeError(
            "GPU kernel self-test FAILED -- torch cannot execute on this GPU "
            f"({type(e).__name__}: {e}). Torch was likely reinstalled with a "
            "mismatched CUDA build by a pip dependency. The torch-constraints "
            "pin should prevent this; if it still fails, the Kaggle base torch "
            "doesn't match the assigned GPU -- try a different Accelerator "
            "(e.g. switch T4 x2 <-> P100) and re-run.") from e
else:
    raise RuntimeError("No CUDA GPU visible -- set Accelerator = GPU in Settings.")

# %% --- Run training ------------------------------------------------------
# We override --epochs and --batch-size here. The training script handles
# its own GPU detection (train.py picks up cuda automatically).

import os
os.chdir(str(TRAIN_DIR))

# LR schedule: StepLR /1.4 every 10 epochs (gamma=1/1.4) over the full 100. Scaled
# to 100 ep (NOT the 640gray /1.4-every-5, which would freeze LR to ~1e-6 by ~ep60
# and starve the QAT phase). Anneals 1e-3 -> ~1.9e-4 at the QAT handoff (ep50) ->
# ~3e-5 by ep100 -- a useful LR through both FP32 and QAT phases.
_STEP_LR_YAML = """---
lr_schedulers:
  step_div14:
    class: StepLR
    step_size: 10
    gamma: 0.7142857142857143

policies:
  - lr_scheduler:
      instance_name: step_div14
    starting_epoch: 0
    ending_epoch: 100
    frequency: 1
"""
_step_lr_path = TRAIN_DIR / "policies" / "step_div14_lr.yaml"
_step_lr_path.write_text(_STEP_LR_YAML)
print(f"Wrote StepLR (/1.4 every 10 epochs, anneals over 100) -> {_step_lr_path}")

# EResFD-lite32: 100 epochs, FP32 0-49 + QAT 50-99, FROM SCRATCH, 224x160.
#   - --model ai85eresfdlite32 (32ch standard-conv FPN; ai8xize-confirmed on chip)
#   - --dataset widerface_aug_eresfd : LANDSCAPE 224x160 (W=224,H=160) -- matches
#     WiderFace's 86%-landscape data + the 640x480 deploy camera (vs old portrait)
#     (W=160) -- the model's FPN needs it; 224x168 would crash on prior-count.
#   - PLAIN CE via obj_detection_params_facedet_rebaseline.yaml (focal OFF -- its
#     code path is buggy). Same aug+CE recipe that gave v2 its 13.2%.
#   - lr 1e-3, StepLR /1.4 every 10 epochs (anneals over the full 100; ~1.9e-4 at
#     the QAT handoff at ep50, ~3e-5 by ep100), wd 5e-4, Adam. Watch the live curves.
#   - QAT at epoch 50 (qat_policy_facedet_scratch.yaml) -> deployable INT8 model.
#   - NO --head-lr-mult: this model's heads (loc_p2/cl_p2...) are top-level, NOT
#     under self.pred_convs, so the partition would no-op. Omitted intentionally.
training_args = [
    sys.executable, "train.py",
    "--deterministic",
    "--print-freq", "50",
    "--epochs", "100",
    "--optimizer", "Adam",
    "--lr", "1e-3",                 # StepLR /1.4 every 10 ep (anneals 1e-3->~3e-5 over 100)
    "--compress", f"{TRAIN_DIR}/policies/step_div14_lr.yaml",  # StepLR (written above)
    "--wd", "5e-4",
    "--model", "ai85eresfdlite32",
    "--use-bias",
    "--dataset", "widerface_aug_eresfd",   # LANDSCAPE 224x160 (W=224,H=160)
    "--data", f"{TRAIN_DIR}/datasets",
    "--device", "MAX78000",
    "--obj-detection",
    "--obj-detection-params",
    f"{TRAIN_DIR}/parameters/obj_detection_params_facedet_rebaseline.yaml",
    "--batch-size", "64",
    "--workers", "4",
    "--gpus", "0",
    "--qat-policy", f"{TRAIN_DIR}/policies/qat_policy_facedet_scratch.yaml",
    "--validation-split", "0.1",
    # Keep torch.compile off (ai8x.apply_scales walks the FX graph; compiled
    # nodes lack meta['nn_module_stack']).
    "--compiler-mode", "none",
    "--out-dir", "/kaggle/working/logs",
]

# Warm-start v3's backbone from v2 via the tolerant (partial) lean-load.
if WARMSTART_CKPT_PATH is not None:
    training_args += ["--exp-load-weights-from", WARMSTART_CKPT_PATH]
    print(f"Warm-starting from: {WARMSTART_CKPT_PATH} "
          f"(backbone only; v3 heads at random init; FP32, no QAT)")
else:
    print("No warm-start checkpoint -- training v3 from RANDOM INIT.")

print("Launching training...")
print(" ".join(training_args))
print()

# Run training with LIVE plots of train loss / val loss / val mAP, parsed from the
# train.py stdout stream (updates each epoch + mid-epoch; saved to /kaggle/working).
import subprocess, re, csv
from collections import deque
import matplotlib.pyplot as plt
from IPython.display import clear_output, display

_re_train = re.compile(r"Epoch:\s*\[(\d+)\]\[\s*(\d+)/\s*(\d+)\]\s+Overall Loss\s+([\d.]+)")
_re_val   = re.compile(r"==>\s*mAP:\s*([\d.]+)\s+Loss:\s*([\d.]+)")
tr_x, tr_loss = [], []
va_x, va_loss, va_map = [], [], []
recent = deque(maxlen=18)
CURVES_PNG  = "/kaggle/working/eresfd32_live_curves.png"
METRICS_CSV = "/kaggle/working/eresfd32_metrics.csv"

def _redraw():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    if tr_loss: ax1.plot(tr_x, tr_loss, lw=0.8, alpha=0.7, label="train loss")
    if va_loss: ax1.plot(va_x, va_loss, "o-", ms=3, label="val loss")
    ax1.axvline(50, ls="--", c="gray", alpha=0.5, label="QAT @ ep50")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss"); ax1.grid(alpha=0.3)
    ax1.legend(); ax1.set_title("EResFD-lite32 loss (train + val)")
    if va_map:
        ax2.plot(va_x, va_map, "o-", ms=3, color="tab:green")
        ax2.set_title(f"in-train val mAP (pooled -- UNRELIABLE; best={max(va_map):.4f})")
    ax2.axvline(50, ls="--", c="gray", alpha=0.5)
    ax2.set_xlabel("epoch"); ax2.set_ylabel("mAP"); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(CURVES_PNG, dpi=110)
    clear_output(wait=True); display(fig); plt.close(fig)
    print("".join(recent), flush=True)

def _save_csv():
    with open(METRICS_CSV, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["epoch", "val_loss", "val_map"])
        for x, l, mm in zip(va_x, va_loss, va_map): w.writerow([x, l, mm])

proc = subprocess.Popen(training_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        bufsize=1, universal_newlines=True, cwd=str(TRAIN_DIR))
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
    else:
        _n += 1
        if _n % 15 == 0: _redraw()          # mid-epoch refresh for live train loss
proc.wait()
_redraw(); _save_csv()
print(f"\nTraining exit code: {proc.returncode}")
print(f"Live curves -> {CURVES_PNG} ; metrics -> {METRICS_CSV}")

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
# This run does QAT (50-99), so the deployable model is qat_best.pth.tar -- eval it
# WITHOUT --no-qat (a QAT checkpoint has BN folded; --no-qat would mismatch and give
# garbage). The eval auto-selects the 224x160 val set for --model eresfd32.
if ckpts:
    best_ckpt = next((c for c in ckpts if c.endswith("qat_best.pth.tar")), ckpts[0])
    eval_cmd = [
        sys.executable, "eval_widerface_difficulty.py",
        "--checkpoint", best_ckpt,
        "--model", "eresfd32",
        "--data", f"{TRAIN_DIR}/datasets",
        "--device", "MAX78000",
        "--nms-score", "0.05",
        "--label", "eresfd32_qat",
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
    print("\nCompare to v2 baseline: Easy 13.20% / Medium 6.30% / Hard 4.12%.")
else:
    print("Skipping authoritative eval -- no checkpoint found.")


# %% --- Plot training/val loss + in-train mAP curves ---------------------
# Parse the run's .log for per-epoch metrics and save PNGs to /kaggle/working
# (committed in the notebook Output). Log line formats (from train.py/distiller):
#   train (last batch of epoch): "Epoch: [E][ N/  N] ... Overall Loss <x> ... LR <lr>"
#   validation:                  "Epoch: [E][ M/  M]    Loss <vloss>    mAP <map>"
# NOTE: the mAP here is the (now per-image-fixed) in-train _validate() number --
# directional; the authoritative figure is the eval RESULT line above.
import glob as _glob, re as _re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as _plt

_logs = sorted(_glob.glob("/kaggle/working/logs/**/*.log", recursive=True),
               key=os.path.getmtime)
if not _logs:
    print("No .log found -- skipping curve plots.")
else:
    _txt = open(_logs[-1]).read()
    # end-of-epoch train loss: keep the LAST "Overall Loss" seen per epoch
    _tr = {}
    for m in _re.finditer(r"Epoch:\s*\[(\d+)\]\[\s*(\d+)/\s*(\d+)\].*?Overall Loss\s+([\d.]+)", _txt):
        ep, b, tot, loss = int(m[1]), int(m[2]), int(m[3]), float(m[4])
        _tr[ep] = loss  # later batches overwrite -> ends at last batch of epoch
    # validation loss + mAP per epoch (val lines have "Loss .. mAP", no "Overall")
    _vl, _vm = {}, {}
    for m in _re.finditer(r"Epoch:\s*\[(\d+)\]\[\s*\d+/\s*\d+\]\s+Loss\s+([\d.]+)\s+mAP\s+([\d.]+)", _txt):
        ep = int(m[1]); _vl[ep] = float(m[2]); _vm[ep] = float(m[3])

    _te = sorted(_tr); _ve = sorted(_vm)
    print(f"Parsed {len(_te)} train-loss epochs, {len(_ve)} val epochs from {_logs[-1]}")

    # Plot 1: losses
    _plt.figure(figsize=(9, 5))
    if _te:
        _plt.plot(_te, [_tr[e] for e in _te], label="train loss", lw=2)
    if _ve:
        _plt.plot(_ve, [_vl[e] for e in _ve], label="val loss", lw=2)
    _plt.axvline(50, ls="--", c="gray", alpha=.6, label="QAT start (ep50)")
    _plt.xlabel("epoch"); _plt.ylabel("loss"); _plt.title("EResFD-lite32 loss")
    _plt.legend(); _plt.grid(alpha=.3); _plt.tight_layout()
    _plt.savefig("/kaggle/working/eresfd32_curves_loss.png", dpi=120)
    print("saved /kaggle/working/eresfd32_curves_loss.png")

    # Plot 2: in-train mAP
    _plt.figure(figsize=(9, 5))
    if _ve:
        _plt.plot(_ve, [_vm[e] * 100 for e in _ve], label="in-train val mAP@0.5", lw=2, c="green")
        _best = max(_ve, key=lambda e: _vm[e])
        _plt.scatter([_best], [_vm[_best] * 100], c="red", zorder=5,
                     label=f"best {_vm[_best]*100:.2f}% @ ep{_best}")
    _plt.axhline(13.2, ls=":", c="orange", label="v2 baseline 13.2%")
    _plt.axvline(50, ls="--", c="gray", alpha=.6, label="QAT start")
    _plt.xlabel("epoch"); _plt.ylabel("mAP@0.5 (%)")
    _plt.title("EResFD-lite32 in-train val mAP (directional; see eval RESULT for authoritative)")
    _plt.legend(); _plt.grid(alpha=.3); _plt.tight_layout()
    _plt.savefig("/kaggle/working/eresfd32_curves_map.png", dpi=120)
    print("saved /kaggle/working/eresfd32_curves_map.png")
