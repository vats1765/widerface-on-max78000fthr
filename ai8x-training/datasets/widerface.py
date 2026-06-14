#
# WIDER FACE dataset loader for TinySSD-Face (MAX78000)
#
# Training-time augmentations (none of these run on the microcontroller; they
# only shape what the network LEARNS so it generalises at inference time):
#
#   PHOTOMETRIC (image-only, no bbox change):
#     RandomCLAHE        - local-tile contrast equalisation (LAB L-channel)
#     RandomAdjustSharp  - edge enhancement
#     ColorJitter        - brightness/contrast/saturation/hue
#     RandomGrayscale    - colour-cast robustness
#     RandomGaussianBlur - motion-blur robustness
#
#   GEOMETRIC (bbox-aware):
#     hflip              - horizontal flip
#     SSD expand         - "zoom out" onto a larger mean-filled canvas
#     SSD random_crop    - "zoom in" with IoU-aware bbox keep
#     Mosaic-4           - 4-image 2x2 mosaic at half scale (YOLO-style)
#
import os
import random
import numpy as np
import torch
import cv2
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF

# Normalized face-height thresholds (relative to preprocessed image)
EASY_MIN_H = 0.05      # ~40 px in 128-tall image  - WiderFace "Easy"
MEDIUM_MIN_H = 0.02    # ~16 px                    - WiderFace "Medium"


# ---------------------------------------------------------------------------
# Photometric augmentations
# ---------------------------------------------------------------------------

class RandomCLAHE:
    """
    Contrast-Limited Adaptive Histogram Equalisation on the LAB L-channel.
    Better than PIL's global RandomEqualize for face images because it
    operates on local tiles and won't blow out already-bright regions.
    Used by MTCNN/RetinaFace preprocessing pipelines.
    """
    def __init__(self, p=0.3, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.p = p
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


class RandomMotionBlur:
    """
    Directional (linear) motion blur using a 1-D kernel at a random angle.
    Targets the WiderFace "difficult" subset where many faces are blurred by
    subject or camera motion -- GaussianBlur smooths uniformly and doesn't
    teach the network the directional smearing pattern.
    """
    def __init__(self, p=0.2, kernel_sizes=(5, 7, 9)):
        self.p = p
        self.kernel_sizes = kernel_sizes

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        ksize = random.choice(self.kernel_sizes)
        angle_deg = random.uniform(0.0, 180.0)
        # Build a 1-D motion kernel rotated to angle_deg
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((ksize / 2 - 0.5, ksize / 2 - 0.5),
                                      angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
        kernel /= max(kernel.sum(), 1e-6)
        arr = cv2.filter2D(np.array(img), -1, kernel)
        return Image.fromarray(arr)


_RANDOM_CLAHE = RandomCLAHE(p=0.3)
_RANDOM_SHARPNESS = T.RandomAdjustSharpness(sharpness_factor=2.0, p=0.3)
_COLOR_JITTER = T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1)
_RANDOM_GRAYSCALE = T.RandomGrayscale(p=0.1)
_RANDOM_BLUR = T.RandomApply(
    [T.GaussianBlur(kernel_size=5, sigma=(0.5, 1.5))], p=0.2
)
_RANDOM_MOTION_BLUR = RandomMotionBlur(p=0.2)

# CutOut / RandomErasing: simulates partial occlusion (hands, hair, glasses).
# Small patches (scale=0.02-0.08 of image area) so a single hole rarely covers
# a whole face -- the network learns to detect partially-occluded faces.
# value='random' samples per-pixel noise inside the hole (more diverse than
# a constant fill).
_RANDOM_ERASING = T.RandomErasing(
    p=0.25, scale=(0.02, 0.08), ratio=(0.3, 3.3), value='random',
)


# ---------------------------------------------------------------------------
# Geometric augmentations (bbox-aware)
# ---------------------------------------------------------------------------

def _boxes_yolo_to_xyxy_px(boxes, W, H):
    """yolo (cx,cy,w,h) normalised -> (x1,y1,x2,y2) pixel."""
    out = []
    for cx, cy, w, h in boxes:
        x1 = (cx - w / 2) * W
        y1 = (cy - h / 2) * H
        x2 = (cx + w / 2) * W
        y2 = (cy + h / 2) * H
        out.append([x1, y1, x2, y2])
    return out


def _boxes_xyxy_px_to_yolo(boxes_px, W, H):
    """(x1,y1,x2,y2) pixel -> yolo (cx,cy,w,h) normalised."""
    out = []
    for x1, y1, x2, y2 in boxes_px:
        w = (x2 - x1) / W
        h = (y2 - y1) / H
        cx = (x1 + x2) / (2 * W)
        cy = (y1 + y2) / (2 * H)
        out.append([cx, cy, w, h])
    return out


def ssd_random_expand(img, boxes, p=0.5, max_ratio=4.0,
                      fill=(114, 114, 114)):
    """
    "Zoom out": place img on a larger mean-filled canvas at a random position.
    Forces the network to see faces at smaller scales than the dataset provides.
    """
    if random.random() >= p or not boxes:
        return img, boxes

    W, H = img.size
    ratio = random.uniform(1.2, max_ratio)
    new_W = int(W * ratio)
    new_H = int(H * ratio)
    left = random.randint(0, new_W - W)
    top = random.randint(0, new_H - H)

    canvas = Image.new("RGB", (new_W, new_H), fill)
    canvas.paste(img, (left, top))

    new_boxes = []
    for cx, cy, w, h in boxes:
        new_cx = (cx * W + left) / new_W
        new_cy = (cy * H + top) / new_H
        new_w = w * W / new_W
        new_h = h * H / new_H
        new_boxes.append([new_cx, new_cy, new_w, new_h])
    return canvas, new_boxes


def ssd_random_crop(img, boxes, labels, p=0.5,
                    min_overlap_options=(None, 0.1, 0.3, 0.5, 0.7, 0.9),
                    min_face_h=0.0, max_trials=50):
    """
    "Zoom in": sample a random crop. The crop is accepted if at least one face
    has IoU/coverage >= min_overlap with the crop, where min_overlap is sampled
    each call (None = use whole image with prob 1/6 - keeps original samples).
    Faces fully inside the crop are kept; partial faces are clipped/dropped.
    """
    if random.random() >= p or not boxes:
        return img, boxes, labels

    W, H = img.size

    for _ in range(max_trials):
        min_overlap = random.choice(min_overlap_options)
        if min_overlap is None:
            return img, boxes, labels

        crop_w = random.uniform(0.3, 1.0) * W
        crop_h = random.uniform(0.3, 1.0) * H
        if not (0.5 < crop_w / crop_h < 2.0):
            continue
        crop_w = int(crop_w); crop_h = int(crop_h)
        left = random.randint(0, W - crop_w)
        top = random.randint(0, H - crop_h)
        right = left + crop_w
        bottom = top + crop_h

        boxes_px = _boxes_yolo_to_xyxy_px(boxes, W, H)

        # Need at least one box with sufficient coverage by the crop
        coverages = []
        for x1, y1, x2, y2 in boxes_px:
            ix1 = max(x1, left); iy1 = max(y1, top)
            ix2 = min(x2, right); iy2 = min(y2, bottom)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area = max(1e-6, (x2 - x1) * (y2 - y1))
            coverages.append(inter / area)
        if max(coverages) < min_overlap:
            continue

        # Accept crop. Keep boxes whose center is inside, clip to crop bounds.
        kept_px = []
        kept_lbl = []
        for (x1, y1, x2, y2), lbl, cov in zip(boxes_px, labels, coverages):
            cx_px = (x1 + x2) / 2
            cy_px = (y1 + y2) / 2
            if not (left <= cx_px < right and top <= cy_px < bottom):
                continue
            nx1 = max(x1, left) - left
            ny1 = max(y1, top) - top
            nx2 = min(x2, right) - left
            ny2 = min(y2, bottom) - top
            if nx2 <= nx1 or ny2 <= ny1:
                continue
            # Drop boxes that became too small for the min-face filter
            if (ny2 - ny1) / crop_h < min_face_h:
                continue
            kept_px.append([nx1, ny1, nx2, ny2])
            kept_lbl.append(lbl)

        new_img = img.crop((left, top, right, bottom))
        new_boxes = _boxes_xyxy_px_to_yolo(kept_px, crop_w, crop_h)
        return new_img, new_boxes, kept_lbl

    return img, boxes, labels


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class WiderFaceSSD(Dataset):
    """
    WIDER FACE loader. Augmentation knobs (used when augment=True, split=train):

      mosaic_prob   - probability a sample is built as a 4-image mosaic.
                      Mosaic packs 4 images into a 2x2 grid then downsamples
                      to target size, halving every face's normalised scale.
                      Hugely boosts small-face training signal.
      expand_prob   - probability of SSD-style "zoom out" on non-mosaic samples.
      crop_prob     - probability of SSD-style "zoom in" on non-mosaic samples.
    """

    TARGET_H = 224
    TARGET_W = 168
    GRAYSCALE = False   # subclasses set True to emit 1-channel tensors (MAX78000 CHW input)

    # Dual-view KD (off by default). When DUAL_KD is True, __getitem__ forks ONE
    # augmented frame into TWO views: a teacher view (RGB, TEACHER_H x TEACHER_W) and
    # a student view (STUDENT_H x STUDENT_W, grayscaled). Used by WiderFaceSSD640DualKD
    # for high-res RGB-teacher distillation of the 640gray student. Boxes are
    # normalized, so the SAME (boxes, labels) is valid for both resolutions.
    DUAL_KD = False
    TEACHER_H = 768
    TEACHER_W = 1024
    STUDENT_H = 480
    STUDENT_W = 640

    def __init__(self, root="datasets/widerface", split="train", min_face_h=0.0,
                 augment=False, mosaic_prob=0.5, expand_prob=0.5, crop_prob=0.5,
                 blur_aug=True):
        self.root = Path(root)
        self.split = split
        self.min_face_h = min_face_h
        self.augment = augment and (split == "train")
        self.mosaic_prob = mosaic_prob if self.augment else 0.0
        self.expand_prob = expand_prob if self.augment else 0.0
        self.crop_prob = crop_prob if self.augment else 0.0
        # blur_aug=False disables Gaussian+motion blur (the photometric augs that
        # soften already-low-fidelity tiny faces); other photometric augs stay on.
        self.blur_aug = blur_aug and self.augment

        self.img_dir = self.root / split / "images"
        self.lbl_dir = self.root / split / "labels"

        self.images = sorted(self.img_dir.glob("*.jpg"))
        self.resize = T.Resize((self.TARGET_H, self.TARGET_W))

    def __len__(self):
        return len(self.images)

    def _read_labels(self, lbl_path):
        boxes, labels = [], []
        with open(lbl_path, "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, w, h = map(float, parts)
                if h < self.min_face_h:
                    continue
                boxes.append([cx, cy, w, h])
                labels.append(int(cls) + 1)  # 0=background, 1=face
        return boxes, labels

    def _build_mosaic(self, idx):
        """
        4-image 2x2 mosaic. Each source is resized to (TARGET_W, TARGET_H),
        pasted into one quadrant of a 2W x 2H canvas, then the canvas is
        resized back to (TARGET_W, TARGET_H). Net effect: every face is at
        half its original normalised scale, packed 4x denser per sample.
        """
        W, H = self.TARGET_W, self.TARGET_H
        canvas = Image.new("RGB", (2 * W, 2 * H), (114, 114, 114))

        n = len(self.images)
        srcs = [idx] + [random.randint(0, n - 1) for _ in range(3)]
        quadrants = [(0, 0), (W, 0), (0, H), (W, H)]

        all_boxes, all_labels = [], []
        for q, src_idx in enumerate(srcs):
            img_path = self.images[src_idx]
            lbl_path = self.lbl_dir / (img_path.stem + ".txt")
            src = Image.open(img_path).convert("RGB").resize((W, H))
            src_boxes, src_labels = self._read_labels(lbl_path)
            x_off, y_off = quadrants[q]
            canvas.paste(src, (x_off, y_off))
            for cx, cy, w, h in src_boxes:
                new_cx = (cx * W + x_off) / (2 * W)
                new_cy = (cy * H + y_off) / (2 * H)
                new_w = w / 2
                new_h = h / 2
                if new_h < self.min_face_h:
                    continue
                all_boxes.append([new_cx, new_cy, new_w, new_h])
            all_labels.extend([lbl for (_, _, _, h), lbl in
                               zip(src_boxes, src_labels) if h / 2 >= self.min_face_h])

        mosaic_img = canvas.resize((W, H))
        return mosaic_img, all_boxes, all_labels

    def __getitem__(self, idx):
        # Build the sample (mosaic OR standard load + optional expand/crop)
        if random.random() < self.mosaic_prob:
            img, boxes, labels = self._build_mosaic(idx)
        else:
            img_path = self.images[idx]
            lbl_path = self.lbl_dir / (img_path.stem + ".txt")
            img = Image.open(img_path).convert("RGB")
            img = self.resize(img)
            boxes, labels = self._read_labels(lbl_path)

            if self.augment:
                img, boxes = ssd_random_expand(img, boxes, p=self.expand_prob)
                img, boxes, labels = ssd_random_crop(
                    img, boxes, labels, p=self.crop_prob,
                    min_face_h=self.min_face_h,
                )
                # Restore canonical target size after expand/crop
                img = img.resize((self.TARGET_W, self.TARGET_H))

        # Photometric augs (always at canonical size)
        if self.augment:
            if random.random() < 0.5:
                img = TF.hflip(img)
                boxes = [[1.0 - cx, cy, w, h] for cx, cy, w, h in boxes]

            img = _RANDOM_CLAHE(img)
            img = _RANDOM_SHARPNESS(img)
            img = _COLOR_JITTER(img)
            img = _RANDOM_GRAYSCALE(img)
            if self.blur_aug:
                img = _RANDOM_BLUR(img)
                img = _RANDOM_MOTION_BLUR(img)

        # Dual-view KD: fork the augmented RGB PIL frame into a teacher view (full-res
        # RGB at TEACHER_H x TEACHER_W) and a student view (downscaled to
        # STUDENT_H x STUDENT_W + grayscale). Taken BEFORE the student's grayscale
        # collapse / CutOut so the teacher view stays a clean RGB image. Same augmented
        # geometry; the normalized boxes below are valid for both.
        teacher_view = None
        if self.DUAL_KD:
            teacher_view = TF.to_tensor(
                img.resize((self.TEACHER_W, self.TEACHER_H)))      # (3, TH, TW) [0,1]
            img = img.resize((self.STUDENT_W, self.STUDENT_H)).convert("L")

        # Grayscale models: collapse to 1 channel AFTER all (RGB-based) photometric
        # augs so CLAHE / colour-jitter still apply. The on-disk image may already be
        # grayscale-as-RGB; convert("L") makes it a true single channel either way.
        if self.GRAYSCALE:
            img = img.convert("L")

        img = TF.to_tensor(img)

        # CutOut after to_tensor (RandomErasing operates on [C, H, W] tensors).
        # Only applied during training -- gated by self.augment.
        if self.augment:
            img = _RANDOM_ERASING(img)

        if boxes:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            # Drop zero-area boxes (would cause log(0) NaN in loss encoding)
            valid = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
            boxes, labels = boxes[valid], labels[valid]
            # Convert YOLO (cx,cy,w,h) -> boundary (x1,y1,x2,y2) for multiboxloss
            boxes_xy = torch.stack([
                boxes[:, 0] - boxes[:, 2] / 2,
                boxes[:, 1] - boxes[:, 3] / 2,
                boxes[:, 0] + boxes[:, 2] / 2,
                boxes[:, 1] + boxes[:, 3] / 2,
            ], dim=1).clamp_(0, 1)
        else:
            boxes_xy = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        if teacher_view is not None:
            return (img, teacher_view), (boxes_xy, labels)
        return img, (boxes_xy, labels)


def collate_fn(batch):
    imgs, targets = zip(*batch)
    return torch.stack(imgs, 0), list(targets)


def collate_fn_dualkd(batch):
    """Collate for dual-view KD. Train items are ((student, teacher), target); val
    items are (image, target). Returns ((student_batch, teacher_batch), targets) for
    the dual case and (image_batch, targets) for the single case -- so the val / eval /
    validate() path (single-tensor) is unchanged and only train batches carry the
    extra teacher view."""
    imgs, targets = zip(*batch)
    if isinstance(imgs[0], (tuple, list)):
        student = torch.stack([im[0] for im in imgs], 0)
        teacher = torch.stack([im[1] for im in imgs], 0)
        return (student, teacher), list(targets)
    return torch.stack(imgs, 0), list(targets)


# ---------------------------------------------------------------------------
# Dataset loader functions
# ---------------------------------------------------------------------------

def widerface(data, load_train=True, load_test=True):
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD(root=root, split="train") if load_train else None
    test_ds = WiderFaceSSD(root=root, split="val") if load_test else None
    return train_ds, test_ds


def widerface_aug(data, load_train=True, load_test=True):
    """All faces + full augmentation pipeline (mosaic + SSD expand/crop + photometric)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD(root=root, split="train", augment=True) if load_train else None
    test_ds = WiderFaceSSD(root=root, split="val") if load_test else None
    return train_ds, test_ds


class WiderFaceSSD160(WiderFaceSSD):
    """224x160 (W=160) variant for ai85eresfdlite32's clean-FPN input.
    Only the resize width changes; all aug/label logic is inherited."""
    TARGET_W = 160


def widerface_160(data, load_train=True, load_test=True):
    """All faces, no aug, 224x160 (for ai85eresfdlite32)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD160(root=root, split="train") if load_train else None
    test_ds = WiderFaceSSD160(root=root, split="val") if load_test else None
    return train_ds, test_ds


def widerface_aug_160(data, load_train=True, load_test=True):
    """All faces + TINY-FACE-TUNED augmentation, 224x160 (for ai85eresfdlite32).

    Tuned vs the default aug: `expand` (gray zoom-out, up to 4x) is DISABLED -- it
    shrinks already-tiny faces below the smallest anchor (~16px) and pads with gray
    the deploy camera never produces. `mosaic` reduced 0.5->0.3 (it also halves
    face size). `crop` kept (zooms IN -> larger faces) + photometric kept (size-
    preserving). Goal: stop destroying the tiny faces this model is built to detect.
    """
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD160(root=root, split="train", augment=True,
                               mosaic_prob=0.3, expand_prob=0.0,
                               crop_prob=0.5, blur_aug=False) if load_train else None
    test_ds = WiderFaceSSD160(root=root, split="val") if load_test else None
    return train_ds, test_ds


class WiderFaceSSDEResFD(WiderFaceSSD):
    """LANDSCAPE 224x160 (W=224, H=160) for ai85eresfdlite32. WiderFace is 86%
    landscape (median aspect ~1.46), so a landscape frame ~matches the data (vs the
    old W=160 portrait that stretched it ~2x) and the 640x480 deploy camera. RGB.
    Clean FPN 2x chain: H 160->40->20->10->5, W 224->56->28->14->7."""
    TARGET_H = 160
    TARGET_W = 224


def widerface_eresfd(data, load_train=True, load_test=True):
    """All faces, no aug, landscape 224x160 (for ai85eresfdlite32)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSDEResFD(root=root, split="train") if load_train else None
    test_ds = WiderFaceSSDEResFD(root=root, split="val") if load_test else None
    return train_ds, test_ds


def widerface_aug_eresfd(data, load_train=True, load_test=True):
    """Landscape 224x160 + TINY-FACE-TUNED aug (mosaic 0.3, no expand, crop 0.5,
    no blur) -- same curated set as widerface_aug_160, landscape frame."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSDEResFD(root=root, split="train", augment=True,
                                  mosaic_prob=0.3, expand_prob=0.0,
                                  crop_prob=0.5, blur_aug=False) if load_train else None
    test_ds = WiderFaceSSDEResFD(root=root, split="val") if load_test else None
    return train_ds, test_ds


class WiderFaceSSD640Gray(WiderFaceSSD):
    """640x480 GRAYSCALE variant for ai85tinierssdface640 (MAX78000 1-ch CHW input).
    Only the resize target + channel count change; all aug/label logic is inherited."""
    TARGET_H = 480
    TARGET_W = 640
    GRAYSCALE = True


def widerface_640gray(data, load_train=True, load_test=True):
    """All faces, no aug, 640x480 grayscale (for ai85tinierssdface640)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD640Gray(root=root, split="train") if load_train else None
    test_ds = WiderFaceSSD640Gray(root=root, split="val") if load_test else None
    return train_ds, test_ds


def widerface_aug_640gray(data, load_train=True, load_test=True):
    """640x480 grayscale + Variant-H CURATED aug: photometric + zoom-IN (crop 0.5),
    NO mosaic / NO expand / NO blur (all SHRINK faces -- bad for tiny WiderFace)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD640Gray(root=root, split="train", augment=True,
                                   mosaic_prob=0.0, expand_prob=0.0,
                                   crop_prob=0.5, blur_aug=False) if load_train else None
    test_ds = WiderFaceSSD640Gray(root=root, split="val") if load_test else None
    return train_ds, test_ds


class WiderFaceSSD352Gray(WiderFaceSSD):
    """352x256 GRAYSCALE variant for ai85tinierssdface352 -- the CAMERA-COHERENT
    deploy resolution on the MAX78000FTHR (640-wide capture shears; <=352-wide is
    clean). Landscape 4:3-ish (1.375), so the same plain-resize pipeline as 640gray
    applies (WiderFace median aspect ~1.46). Only the resize target changes; all
    aug/label logic is inherited. Normalized boxes => anchors transfer from 640."""
    TARGET_H = 256
    TARGET_W = 352
    GRAYSCALE = True


def widerface_352gray(data, load_train=True, load_test=True):
    """All faces, no aug, 352x256 grayscale (for ai85tinierssdface352)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD352Gray(root=root, split="train") if load_train else None
    test_ds = WiderFaceSSD352Gray(root=root, split="val") if load_test else None
    return train_ds, test_ds


def widerface_aug_352gray(data, load_train=True, load_test=True):
    """352x256 grayscale + Variant-H CURATED aug: photometric + zoom-IN (crop 0.5),
    NO mosaic / NO expand / NO blur (all SHRINK faces -- bad for tiny WiderFace).
    Mirrors widerface_aug_640gray exactly so a 640-checkpoint warm-start stays valid."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD352Gray(root=root, split="train", augment=True,
                                   mosaic_prob=0.0, expand_prob=0.0,
                                   crop_prob=0.5, blur_aug=False) if load_train else None
    test_ds = WiderFaceSSD352Gray(root=root, split="val") if load_test else None
    return train_ds, test_ds


class WiderFaceSSD640DualKD(WiderFaceSSD640Gray):
    """Dual-view variant for HIGH-RES RGB-teacher KD of the 640gray student.

    Augmentation runs at the TEACHER resolution (1024x768 RGB). __getitem__ returns a
    2-tuple ``((student, teacher), (boxes, labels))`` where:
      - student = grayscale 480x640 -- same curated-aug recipe as widerface_aug_640gray
        (NOT byte-identical: aug runs at 1024 then downscales; values are ~[0,1] but
        RandomErasing(value='random') injects noise outside [0,1], exactly as the
        widerface_aug_640gray baseline does -- so warm-start parity holds).
      - teacher = RGB 768x1024, clean [0,1] (taken before grayscale/CutOut) -- the
        full-res view for the RetinaFace teacher.
    Both come from ONE augmented frame, so geometry matches exactly (normalized boxes
    are shared). Requires the data prepped as >=1024x768 RGB on disk. The val split is
    plain WiderFaceSSD640Gray (single-tensor), so eval / validate() are unchanged."""
    TARGET_H = 768          # augmentation canvas = teacher resolution
    TARGET_W = 1024
    GRAYSCALE = False       # keep RGB through aug; student grayscales at the fork
    DUAL_KD = True
    TEACHER_H = 768
    TEACHER_W = 1024
    STUDENT_H = 480
    STUDENT_W = 640


def widerface_dualkd_640gray(data, load_train=True, load_test=True):
    """High-res RGB-teacher KD loader. train = dual-view (student 640 gray + teacher
    1024x768 RGB from one augmented frame); val = plain 640 grayscale (single tensor).
    Train aug mirrors widerface_aug_640gray (curated: photometric + zoom-in crop 0.5,
    NO mosaic/expand/blur). REQUIRES the data prepped as 1024x768 RGB (not 640 gray)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD640DualKD(root=root, split="train", augment=True,
                                     mosaic_prob=0.0, expand_prob=0.0,
                                     crop_prob=0.5, blur_aug=False) if load_train else None
    test_ds = WiderFaceSSD640Gray(root=root, split="val") if load_test else None
    return train_ds, test_ds


def widerface_easy_medium(data, load_train=True, load_test=True):
    """Train/eval on Easy+Medium faces only (h >= MEDIUM_MIN_H ~ 0.02)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD(root=root, split="train",
                            min_face_h=MEDIUM_MIN_H) if load_train else None
    test_ds = WiderFaceSSD(root=root, split="val",
                           min_face_h=MEDIUM_MIN_H) if load_test else None
    return train_ds, test_ds


def widerface_easy_medium_aug(data, load_train=True, load_test=True):
    """Easy+Medium faces + full augmentation pipeline -- recommended for training."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD(root=root, split="train",
                            min_face_h=MEDIUM_MIN_H, augment=True) if load_train else None
    test_ds = WiderFaceSSD(root=root, split="val",
                           min_face_h=MEDIUM_MIN_H) if load_test else None
    return train_ds, test_ds


def widerface_easy(data, load_train=False, load_test=True):
    """Eval-only: Easy faces (h >= EASY_MIN_H ~ 0.05)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD(root=root, split="train",
                            min_face_h=EASY_MIN_H) if load_train else None
    test_ds = WiderFaceSSD(root=root, split="val",
                           min_face_h=EASY_MIN_H) if load_test else None
    return train_ds, test_ds


def widerface_medium(data, load_train=False, load_test=True):
    """Eval-only: Medium faces (h >= MEDIUM_MIN_H ~ 0.02)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD(root=root, split="train",
                            min_face_h=MEDIUM_MIN_H) if load_train else None
    test_ds = WiderFaceSSD(root=root, split="val",
                           min_face_h=MEDIUM_MIN_H) if load_test else None
    return train_ds, test_ds


def widerface_hard(data, load_train=False, load_test=True):
    """Eval-only: Hard faces (all faces, no height filter)."""
    (data_dir, args) = data
    root = os.path.join(data_dir, 'widerface')
    train_ds = WiderFaceSSD(root=root, split="train") if load_train else None
    test_ds = WiderFaceSSD(root=root, split="val") if load_test else None
    return train_ds, test_ds


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

datasets = [
    {
        'name': 'widerface',
        'input': (3, 224, 168),
        'output': ([1]),
        'loader': widerface,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_aug',
        'input': (3, 224, 168),
        'output': ([1]),
        'loader': widerface_aug,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_160',
        'input': (3, 224, 160),
        'output': ([1]),
        'loader': widerface_160,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_aug_160',
        'input': (3, 224, 160),
        'output': ([1]),
        'loader': widerface_aug_160,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_eresfd',
        'input': (3, 160, 224),
        'output': ([1]),
        'loader': widerface_eresfd,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_aug_eresfd',
        'input': (3, 160, 224),
        'output': ([1]),
        'loader': widerface_aug_eresfd,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_640gray',
        'input': (1, 480, 640),
        'output': ([1]),
        'loader': widerface_640gray,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_aug_640gray',
        'input': (1, 480, 640),
        'output': ([1]),
        'loader': widerface_aug_640gray,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_352gray',
        'input': (1, 256, 352),
        'output': ([1]),
        'loader': widerface_352gray,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_aug_352gray',
        'input': (1, 256, 352),
        'output': ([1]),
        'loader': widerface_aug_352gray,
        'collate': collate_fn,
    },
    {
        # High-res RGB-teacher KD: model sees the STUDENT view (1,480,640); the train
        # loader additionally yields a 1024x768 RGB teacher view threaded to the KD
        # teacher via the train.py stash. collate_fn_dualkd handles both the dual
        # (train) and single (val) item shapes.
        'name': 'widerface_dualkd_640gray',
        'input': (1, 480, 640),
        'output': ([1]),
        'loader': widerface_dualkd_640gray,
        'collate': collate_fn_dualkd,
    },
    {
        'name': 'widerface_easy_medium',
        'input': (3, 224, 168),
        'output': ([1]),
        'loader': widerface_easy_medium,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_easy_medium_aug',
        'input': (3, 224, 168),
        'output': ([1]),
        'loader': widerface_easy_medium_aug,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_easy',
        'input': (3, 224, 168),
        'output': ([1]),
        'loader': widerface_easy,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_medium',
        'input': (3, 224, 168),
        'output': ([1]),
        'loader': widerface_medium,
        'collate': collate_fn,
    },
    {
        'name': 'widerface_hard',
        'input': (3, 224, 168),
        'output': ([1]),
        'loader': widerface_hard,
        'collate': collate_fn,
    },
]
