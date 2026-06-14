###################################################################################################
# RetinaFace-MobileNet0.25 Teacher Wrapper for Knowledge Distillation
#
# This file registers an external (non-ai8x) face detection model as an ai8x KD teacher.
# It adapts the teacher's outputs to the student's anchor space using "image-level KD":
# teacher forward -> decode -> NMS -> re-encode into student's prior box layout.
#
# Student: ai85tinierssdface (1246 priors, 28x21 + 7x5 feature maps)
# Teacher: RetinaFace MobileNet0.25 (3-level FPN, variable prior count)
#
# Usage:
#   --kd-teacher retinaface_mbnet025 \
#   --kd-resume pretrained/retinaface_mbnet025.pth
###################################################################################################
"""
RetinaFace teacher wrapper. Re-encodes teacher detections into the student's anchor space
so Distiller's KnowledgeDistillationPolicy can directly compare teacher and student outputs.
"""
import os
import sys
from math import sqrt

import torch
import torch.nn.functional as F
from torch import nn

# The cloned biubug6/Pytorch_Retinaface lives in models/retinaface/ as a sub-package.
# Its internal "from models.net import ..." was patched to "from .net import ..." so it
# loads correctly when imported as a sub-package of ai8x-training/models/retinaface/.
from .retinaface.models.retinaface import RetinaFace
from .retinaface.layers.functions.prior_box import PriorBox
from .retinaface.utils.box_utils import decode

# Re-shadow the `models` attribute on the retinaface package. Importing the nested
# .retinaface.models sub-package above set `models.retinaface.models` as an attribute,
# which would cause train.py's model-discovery loop to crash when it later iterates
# `package.models` (a module, not a list). An empty list satisfies the iteration.
sys.modules["models.retinaface"].models = []

# Inline the MobileNet0.25 config (copied from data/config.py) so we don't pull in the
# data package, which auto-loads training-only augmentation code with bad top-level imports.
cfg_mnet = {
    "name": "mobilenet0.25",
    "min_sizes": [[16, 32], [64, 128], [256, 512]],
    "steps": [8, 16, 32],
    "variance": [0.1, 0.2],
    "clip": False,
    "loc_weight": 2.0,
    "gpu_train": False,
    "batch_size": 32,
    "ngpu": 1,
    "epoch": 250,
    "decay1": 190,
    "decay2": 220,
    "image_size": 640,
    "pretrain": False,
    "return_layers": {"stage1": 1, "stage2": 2, "stage3": 3},
    "in_channel": 32,
    "out_channel": 64,
}

# ResNet50 config (copied from biubug6 data/config.py). This is the strong
# ("medium/large") teacher backbone. `pretrain: False` -> do NOT pull torchvision
# ImageNet weights; the full Resnet50_Final.pth checkpoint provides every weight.
cfg_re50 = {
    "name": "Resnet50",
    "min_sizes": [[16, 32], [64, 128], [256, 512]],
    "steps": [8, 16, 32],
    "variance": [0.1, 0.2],
    "clip": False,
    "loc_weight": 2.0,
    "gpu_train": True,
    "batch_size": 24,
    "ngpu": 4,
    "epoch": 100,
    "decay1": 70,
    "decay2": 90,
    "image_size": 840,
    "pretrain": False,
    "return_layers": {"layer2": 1, "layer3": 2, "layer4": 3},
    "in_channel": 256,
    "out_channel": 256,
}

_CFG_BY_BACKBONE = {"mobile0.25": cfg_mnet, "resnet50": cfg_re50}

# Student-side constants — must match ai85net-tinierssd-face.py
STUDENT_INPUT_W = 168
STUDENT_INPUT_H = 224
STUDENT_NUM_CLASSES = 3   # background, face, reserved
STUDENT_NUM_PRIORS = 1246
STUDENT_VARIANCE = (0.1, 0.2)

# Student feature-map dims and per-level scales (mirrors TinierSSDFace.create_prior_boxes)
_STUDENT_FMAPS = (("fire9", (28, 21), 0.35715),
                  ("conv12_2", (7, 5),  0.7143))
_STUDENT_ARS = (0.9, 0.75)


def _build_student_priors_cxcy(device="cpu"):
    """Replicate ai85tinierssdface's prior box construction (cx, cy, w, h normalized)."""
    priors = []
    for _, (h_cells, w_cells), scale in _STUDENT_FMAPS:
        for i in range(h_cells):
            for j in range(w_cells):
                cx = (j + 0.5) / w_cells
                cy = (i + 0.5) / h_cells
                for ratio in _STUDENT_ARS:
                    priors.append([cx, cy, scale * sqrt(ratio), scale / sqrt(ratio)])
    return torch.tensor(priors, dtype=torch.float, device=device).clamp_(0, 1)


def _load_v2_student_priors(device="cpu"):
    """Build the student prior boxes by importing the v2 face model and calling its
    own create_prior_boxes(). This makes the v2 model the SINGLE SOURCE OF TRUTH for
    the prior layout, so any runtime patch to the model (e.g. H's small-anchor
    obj_scales['fire4'] 0.15->0.06) is reflected here automatically -- the teacher's
    re-encode targets land in the exact same anchor space the student regresses to.
    Returns (N, 4) cxcy-normalized priors (N == 6230 for v2)."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "ai85net-tinierssd-face-v2.py")
    spec = importlib.util.spec_from_file_location("_kd_student_v2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    priors = mod.TinierSSDFaceV2.create_prior_boxes(device=device)
    return priors.to(device)


def _load_640gray_student_priors(device="cpu"):
    """Build prior boxes by importing the 640x480 grayscale model and calling its own
    create_prior_boxes(). Single source of truth for the 640 model's anchor layout
    (obj_scales 0.025/0.055/0.12/0.26). Returns (N, 4) cxcy-normalized (N == 12740)."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "ai85net-tinierssd-face-640gray.py")
    spec = importlib.util.spec_from_file_location("_kd_student_640gray", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    priors = mod.TinierSSDFace640.create_prior_boxes(device=device)
    return priors.to(device)


def _encode_to_student(boxes_xyxy, priors_cxcy, variance=STUDENT_VARIANCE):
    """
    For each student prior, find the highest-overlap teacher box (if any) and encode it as the
    regression target relative to that prior. Mirrors the encoding used for ground truth.
    Returns: (locs_encoded[1246,4], cls_target[1246])  with cls_target in {0=bg, 1=face}.
    """
    n_priors = priors_cxcy.size(0)
    if boxes_xyxy.numel() == 0:
        return torch.zeros(n_priors, 4), torch.zeros(n_priors, dtype=torch.long)

    # Convert priors to xyxy
    priors_xyxy = torch.cat(
        [priors_cxcy[:, :2] - priors_cxcy[:, 2:] / 2,
         priors_cxcy[:, :2] + priors_cxcy[:, 2:] / 2], dim=1
    )

    # Jaccard overlap (n_priors, n_boxes)
    inter_lt = torch.max(priors_xyxy[:, None, :2], boxes_xyxy[None, :, :2])
    inter_rb = torch.min(priors_xyxy[:, None, 2:], boxes_xyxy[None, :, 2:])
    wh = (inter_rb - inter_lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    pa = ((priors_xyxy[:, 2] - priors_xyxy[:, 0]) *
          (priors_xyxy[:, 3] - priors_xyxy[:, 1]))[:, None]
    ba = ((boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) *
          (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]))[None, :]
    iou = inter / (pa + ba - inter + 1e-9)

    best_iou, best_idx = iou.max(dim=1)
    matched_xyxy = boxes_xyxy[best_idx]

    # Encode matched box wrt prior as (dx, dy, dw, dh)
    matched_cxcy = torch.stack([
        (matched_xyxy[:, 0] + matched_xyxy[:, 2]) / 2,
        (matched_xyxy[:, 1] + matched_xyxy[:, 3]) / 2,
        matched_xyxy[:, 2] - matched_xyxy[:, 0],
        matched_xyxy[:, 3] - matched_xyxy[:, 1],
    ], dim=1)
    gcx = (matched_cxcy[:, 0] - priors_cxcy[:, 0]) / (variance[0] * priors_cxcy[:, 2])
    gcy = (matched_cxcy[:, 1] - priors_cxcy[:, 1]) / (variance[0] * priors_cxcy[:, 3])
    gw = torch.log(matched_cxcy[:, 2] / priors_cxcy[:, 2] + 1e-9) / variance[1]
    gh = torch.log(matched_cxcy[:, 3] / priors_cxcy[:, 3] + 1e-9) / variance[1]
    locs = torch.stack([gcx, gcy, gw, gh], dim=1)

    # Looser match: IoU >= 0.2 is positive. The student's priors are large (designed for
    # portrait-style single faces). When the teacher detects small distributed faces (crowd
    # scenes), strict IoU 0.5 yields zero matches. Lower threshold preserves KD signal.
    cls = torch.zeros(n_priors, dtype=torch.long)
    cls[best_iou >= 0.2] = 1
    return locs, cls


def _nms_cpu(boxes, scores, iou_thr=0.4, topk=50):
    """Simple per-class NMS (CPU, no external deps)."""
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    order = scores.argsort(descending=True)[:topk]
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = boxes[rest, 0].clamp(min=boxes[i, 0].item())
        yy1 = boxes[rest, 1].clamp(min=boxes[i, 1].item())
        xx2 = boxes[rest, 2].clamp(max=boxes[i, 2].item())
        yy2 = boxes[rest, 3].clamp(max=boxes[i, 3].item())
        w = (xx2 - xx1).clamp(min=0)
        h = (yy2 - yy1).clamp(min=0)
        inter = w * h
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (a_i + a_r - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return torch.tensor(keep, dtype=torch.long)


class RetinaFaceTeacher(nn.Module):
    """
    Wraps biubug6/Pytorch_Retinaface MobileNet0.25 as an ai8x KD teacher.
    Forward returns (locs, classes_scores) shaped exactly like the student's output.
    """

    def __init__(self, num_classes=STUDENT_NUM_CLASSES,
                 num_channels=3, dimensions=(STUDENT_INPUT_W, STUDENT_INPUT_H),
                 bias=True, backbone="mobile0.25", student_version="v1",
                 hires_rgb=False,
                 **kwargs):  # pylint: disable=unused-argument
        super().__init__()
        # NOTE: ai8x args (num_channels, bias, dimensions, etc.) are accepted but ignored —
        # this model never runs on the MAX78000. They exist only for create_model() compatibility.

        if backbone not in _CFG_BY_BACKBONE:
            raise ValueError(f"backbone must be one of {list(_CFG_BY_BACKBONE)}, got {backbone!r}")
        self.cfg = _CFG_BY_BACKBONE[backbone]
        self.backbone = backbone
        self.student_version = student_version
        self.input_w = dimensions[0] if dimensions else STUDENT_INPUT_W
        self.input_h = dimensions[1] if dimensions else STUDENT_INPUT_H
        self.num_classes = num_classes

        # Teacher input resolution.
        #  - hires_rgb (the new 640gray KD path): the dual-view dataloader feeds a
        #    full-res RGB 1024x768 view via the train.py stash; the teacher consumes it
        #    directly (no 1ch->3ch, no upsample) and un-normalizes [0,1]->[0,255]
        #    correctly (the legacy path's x*128+128 assumed a [-1,1] input the loader
        #    never actually produced -- see forward()). 4:3 to match the 640x480 student.
        #  - legacy: RetinaFace was trained at 640x640; the gray student tensor is
        #    1ch->3ch expanded and upsampled to 640x640.
        self.hires_rgb = hires_rgb
        if hires_rgb:
            self.teacher_h, self.teacher_w = 768, 1024     # (H, W), 4:3
        else:
            self.teacher_h = 640
            self.teacher_w = 640
        # Optional teacher forward sub-batching (no-grad) to cap VRAM at hi-res, and the
        # size floor below which a teacher face has no matchable student prior
        # (smallest 640gray prior ~13.9 px tall; faces shorter than this normalized
        # height are impossible targets). Both env-tunable.
        self.teacher_chunk = int(os.environ.get("KD_TEACHER_CHUNK", "2"))
        self.min_teacher_face_h = float(os.environ.get("KD_MIN_FACE_H", "0.012"))

        self.teacher = RetinaFace(cfg=self.cfg, phase="test")
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        # Self-load weights from the RETINAFACE_WEIGHTS env var. This is the
        # ROBUST teacher-weight path: distiller's load_lean_checkpoint runs a
        # name+shape match against model.state_dict() (keys prefixed 'teacher.'),
        # which matches ZERO of the bare RetinaFace keys -> teacher would stay
        # random if we relied on --kd-resume. Loading here in __init__ sidesteps
        # that entirely; any later (empty) lean-load is a harmless no-op.
        self._load_weights_from_env()

        # Teacher priors at teacher's internal resolution (H, W)
        priorbox = PriorBox(self.cfg, image_size=(self.teacher_h, self.teacher_w))
        self.register_buffer("teacher_priors", priorbox.forward(), persistent=False)

        # Student priors in cxcy normalized format. v2 imports the real model's
        # create_prior_boxes() (reflects H's small-anchor patch); v1 uses the
        # hardcoded legacy builder.
        if student_version == "640gray":
            _student_priors = _load_640gray_student_priors()
        elif student_version == "v2":
            _student_priors = _load_v2_student_priors()
        else:
            _student_priors = _build_student_priors_cxcy()
        self.register_buffer("student_priors", _student_priors, persistent=False)
        self.num_priors = _student_priors.size(0)

        # Lower threshold than the inference default — borderline detections still
        # give useful soft KD signal even at lower confidence.
        self.score_thr = 0.3
        self.iou_thr = 0.4
        self.topk = 50

    def _load_weights_from_env(self, env_var="RETINAFACE_WEIGHTS"):
        """Load RetinaFace weights from a file named by the env var. Handles both a
        bare OrderedDict and a wrapped {'state_dict': ...} checkpoint, and strips a
        'module.' DataParallel prefix. No-op if the env var is unset/empty."""
        path = os.environ.get(env_var, "").strip()
        if not path:
            print(f"[RetinaFaceTeacher] {env_var} unset -> teacher stays at RANDOM init "
                  f"(set it to the {self.backbone} weights for real KD).")
            return
        if not os.path.isfile(path):
            raise FileNotFoundError(f"[RetinaFaceTeacher] {env_var}={path!r} not found")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        missing, unexpected = self.teacher.load_state_dict(sd, strict=False)
        loaded = len(self.teacher.state_dict()) - len(missing)
        print(f"[RetinaFaceTeacher] loaded {loaded}/{len(self.teacher.state_dict())} "
              f"{self.backbone} teacher tensors from {path} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
        if loaded == 0:
            raise RuntimeError(f"[RetinaFaceTeacher] 0 tensors matched from {path} -- "
                               f"wrong backbone weights? (backbone={self.backbone})")

    def load_state_dict(self, state_dict, strict=False):
        """Override so apputils.load_lean_checkpoint can load teacher weights directly."""
        # Strip 'module.' if present (DataParallel save format used by the official repo)
        cleaned = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        return self.teacher.load_state_dict(cleaned, strict=False)

    def forward(self, images):
        """
        images: the STUDENT batch passed by the KD policy. In hires_rgb mode the actual
                teacher input is the full-res RGB 1024x768 view stashed by train.py
                (ai8x.kd_teacher_input); `images` is ignored except as a device/shape
                reference and a defensive fallback.
        returns: (locs[B,num_priors,4], classes_scores[B,num_priors,num_classes])
                 matching the student's output layout exactly.
        """
        if self.hires_rgb:
            # Consume the full-res RGB view (1024x768, [0,1]) stashed for THIS batch by
            # the dual-view train loop. If it's absent the dual-view loader is not active
            # -- REFUSE rather than silently fabricate gray-domain teacher labels from the
            # student tensor (that would quietly poison KD with wrong-domain targets).
            import ai8x as _ai8x  # top-level module; already imported by train.py
            x = getattr(_ai8x, "kd_teacher_input", None)
            if x is None:
                raise RuntimeError(
                    "hires_rgb teacher got no ai8x.kd_teacher_input stash -- the dual-view "
                    "loader (widerface_dualkd_640gray) is not active. Refusing to fabricate "
                    "gray-domain teacher labels from the student view.")
            if x.size(1) == 1:                         # defensive: gray slipped through -> 3ch
                x = x.repeat(1, 3, 1, 1)
            if tuple(x.shape[-2:]) != (self.teacher_h, self.teacher_w):
                x = F.interpolate(x, size=(self.teacher_h, self.teacher_w),
                                  mode="bilinear", align_corners=False)
            # Loader yields [0,1] (TF.to_tensor). Un-normalize to RetinaFace's [0,255].
            x = x * 255.0
        else:
            # Legacy gray-student path: 1ch->3ch, upsample to 640x640. NOTE the x*128+128
            # here assumes a [-1,1] input; the widerface loader actually emits [0,1], so
            # this legacy path is left as-is only for back-compat.
            if images.size(1) == 1:                    # grayscale student -> 3ch
                images = images.repeat(1, 3, 1, 1)
            x = F.interpolate(images, size=(self.teacher_h, self.teacher_w),
                              mode="bilinear", align_corners=False)
            x = x * 128.0 + 128.0

        # BGR-swap + ImageNet mean-subtract (biubug6/Pytorch_Retinaface convention).
        x = x[:, [2, 1, 0], :, :]
        x = x - torch.tensor([104.0, 117.0, 123.0], device=x.device).view(1, 3, 1, 1)

        with torch.no_grad():
            if self.hires_rgb and 0 < self.teacher_chunk < x.size(0):
                # Sub-batch the (no-grad) teacher forward to cap VRAM at 1024x768.
                loc_parts, conf_parts = [], []
                for i in range(0, x.size(0), self.teacher_chunk):
                    lt, ct, _ = self.teacher(x[i:i + self.teacher_chunk])
                    loc_parts.append(lt)
                    conf_parts.append(ct)
                loc_t = torch.cat(loc_parts, 0)
                conf_t = torch.cat(conf_parts, 0)
            else:
                loc_t, conf_t, _ = self.teacher(x)  # (B, n_t, 4), (B, n_t, 2), (B, n_t, 10)

        B = images.size(0)
        out_locs = images.new_zeros(B, self.num_priors, 4)
        out_cls = images.new_zeros(B, self.num_priors, self.num_classes)
        # Default: all priors classified as background (moderate logit, not peaky)
        out_cls[..., 0] = 2.0
        out_cls[..., 1] = -1.0

        priors = self.teacher_priors.to(images.device)

        for b in range(B):
            boxes = decode(loc_t[b], priors, self.cfg["variance"])   # (n_t, 4) cx,cy,w,h normalized
            # decode() actually returns xyxy normalized to [0,1]
            scores = conf_t[b, :, 1]                                  # face class probability

            # Filter by score
            mask = scores > self.score_thr
            boxes, scores = boxes[mask], scores[mask]
            if boxes.numel() == 0:
                continue

            # Size floor: drop teacher faces too small for ANY student prior (impossible
            # targets). boxes are xyxy normalized -> height = y2 - y1. Only meaningful
            # for the hi-res teacher, which can detect sub-student-floor faces.
            if self.min_teacher_face_h > 0:
                keep_h = (boxes[:, 3] - boxes[:, 1]) >= self.min_teacher_face_h
                boxes, scores = boxes[keep_h], scores[keep_h]
                if boxes.numel() == 0:
                    continue

            # NMS in normalized [0,1] coords (consistent with student prior space)
            keep = _nms_cpu(boxes, scores, iou_thr=self.iou_thr, topk=self.topk)
            boxes = boxes[keep]
            scores = scores[keep]

            # Re-encode into student's anchor space
            locs_enc, cls_tgt = _encode_to_student(
                boxes, self.student_priors.to(images.device)
            )
            out_locs[b] = locs_enc
            # Soft class scores: produce moderate logits so softmax distributions are not
            # excessively peaky (peaky distributions blow up the KL distillation term).
            # Logits in [-1, 2] keep softmax in a usable range and let the student learn.
            pos = cls_tgt == 1
            out_cls[b, pos, 0] = -1.0
            out_cls[b, pos, 1] = 2.0
            out_cls[b, ~pos, 0] = 2.0
            out_cls[b, ~pos, 1] = -1.0

        return out_locs, out_cls


def retinaface_mbnet025(pretrained=False, **kwargs):  # pylint: disable=unused-argument
    """Legacy v1 teacher: MobileNet0.25 backbone, v1 student layout (1246 priors, 3 cls)."""
    return RetinaFaceTeacher(backbone="mobile0.25", student_version="v1", **kwargs)


def retinaface_resnet50_v2(pretrained=False, **kwargs):  # pylint: disable=unused-argument
    """STRONG KD teacher for the v2/H student: RetinaFace-ResNet50 re-encoded into v2's
    6230-prior, 2-class output space. Needs Resnet50_Final.pth via --kd-resume."""
    kwargs.setdefault("num_classes", 2)
    return RetinaFaceTeacher(backbone="resnet50", student_version="v2", **kwargs)


def retinaface_mbnet025_v2(pretrained=False, **kwargs):  # pylint: disable=unused-argument
    """Zero-download fallback teacher: MobileNet0.25 (weights already bundled) re-encoded
    into the v2/H student's 6230-prior, 2-class output space."""
    kwargs.setdefault("num_classes", 2)
    return RetinaFaceTeacher(backbone="mobile0.25", student_version="v2", **kwargs)


def retinaface_resnet50_640gray(pretrained=False, **kwargs):  # pylint: disable=unused-argument
    """STRONG KD teacher for the 640x480 GRAYSCALE student (ai85tinierssdface640):
    RetinaFace-ResNet50 re-encoded into the 640 model's 12,740-prior, 2-class space.
    The student's 1-channel input is expanded to 3ch internally. Needs
    Resnet50_Final.pth via RETINAFACE_WEIGHTS."""
    kwargs.setdefault("num_classes", 2)
    kwargs.setdefault("dimensions", (640, 480))
    return RetinaFaceTeacher(backbone="resnet50", student_version="640gray", **kwargs)


def retinaface_mbnet025_640gray(pretrained=False, **kwargs):  # pylint: disable=unused-argument
    """Lighter fallback teacher for the 640gray student (MobileNet0.25)."""
    kwargs.setdefault("num_classes", 2)
    kwargs.setdefault("dimensions", (640, 480))
    return RetinaFaceTeacher(backbone="mobile0.25", student_version="640gray", **kwargs)


def retinaface_resnet50_640rgbhi(pretrained=False, **kwargs):  # pylint: disable=unused-argument
    """HIGH-RES RGB KD teacher for the 640gray student. Same 12,740-prior re-encode as
    retinaface_resnet50_640gray, but the teacher consumes the FULL-RES RGB 1024x768
    view supplied by the dual-view dataloader (widerface_dualkd_640gray) via the
    train.py stash -- not the gray student upsampled. Un-normalizes [0,1]->[0,255]
    correctly (fixing the legacy x*128+128 [-1,1] assumption), and size-filters
    sub-prior-floor detections. Needs Resnet50_Final.pth via RETINAFACE_WEIGHTS."""
    kwargs.setdefault("num_classes", 2)
    kwargs.setdefault("dimensions", (640, 480))
    return RetinaFaceTeacher(backbone="resnet50", student_version="640gray",
                             hires_rgb=True, **kwargs)


def retinaface_mbnet025_640rgbhi(pretrained=False, **kwargs):  # pylint: disable=unused-argument
    """Lighter hi-res RGB fallback teacher (MobileNet0.25) for the 640gray student."""
    kwargs.setdefault("num_classes", 2)
    kwargs.setdefault("dimensions", (640, 480))
    return RetinaFaceTeacher(backbone="mobile0.25", student_version="640gray",
                             hires_rgb=True, **kwargs)


models = [
    {"name": "retinaface_mbnet025", "min_input": 1, "dim": 2},
    {"name": "retinaface_resnet50_v2", "min_input": 1, "dim": 2},
    {"name": "retinaface_mbnet025_v2", "min_input": 1, "dim": 2},
    {"name": "retinaface_resnet50_640gray", "min_input": 1, "dim": 2},
    {"name": "retinaface_mbnet025_640gray", "min_input": 1, "dim": 2},
    {"name": "retinaface_resnet50_640rgbhi", "min_input": 1, "dim": 2},
    {"name": "retinaface_mbnet025_640rgbhi", "min_input": 1, "dim": 2},
]
