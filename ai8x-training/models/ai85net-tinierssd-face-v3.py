###################################################################################################
#
# Custom face-detection SSD (v3) for MAX78000 / ai85.
#
# DESIGN PHILOSOPHY:
#   v3 = v2 (Option D) backbone + 3-anchor head at scale A + tuned anchor scales.
#   The fancy FPN top-down idea from earlier drafts was dropped after a real
#   synthesis dry-run showed the eltwise-add buffer didn't fit per-instance
#   data memory (32 KiB) at 224x168 input. The small-face semantic gap that
#   FPN would have closed is instead targeted via:
#     - Augmentation (CutOut, MotionBlur, mosaic) in datasets/widerface.py
#     - Focal loss option in losses/multiboxloss.py
#     - Knowledge distillation from a RetinaFace teacher (planned v3.1)
#     - 3-anchor head at scale A -- denser tiny-face prior coverage
#
# ARCHITECTURE CHANGES VS v2:
#   1. loc_A : 64 -> 12 (3 anchors x 4 box coords)  [v2 was 64 -> 8]
#   2. cl_A  : 64 -> 6  (3 anchors x 2 classes)     [v2 was 64 -> 4]
#   3. Tuned obj_scales in create_prior_boxes for WiderFace face-size dist
#   4. Aspect ratios at scale A widened: (0.75, 0.90, 1.20) for tiny face
#      pose diversity, with the 1.20 anchor catching tilted/upright faces
#   Total priors: 8,582 (vs v2: 6,230 ; vs official: 1,246)
#
# Only documented ai8x layer types used:
#   - FusedConv2dReLU / FusedConv2dBNReLU / FusedConv2dBN
#   - FusedMaxPoolConv2dReLU / FusedMaxPoolConv2dBNReLU
#
# Constraint compliance: this matches v2's verified layout one-to-one for
# the backbone. The only synthesis-affecting change is the head output
# channel counts at scale A (12 loc + 6 cl), which use more output procs
# but the same per-proc kernel count as v2 (each head proc still reads
# 64 input channels and produces 1 output channel).
#
# Detection scales (input H=224, W=168):
#
#     Scale A : 56 x 42  ->  3 anchors  =  7,056 priors   (tiny  10-25 px)
#     Scale B : 28 x 21  ->  2 anchors  =  1,176 priors   (small 25-55 px)
#     Scale C : 14 x 10  ->  2 anchors  =    280 priors   (med   55-110 px)
#     Scale D :  7 x  5  ->  2 anchors  =     70 priors   (large 110+   px)
#
###################################################################################################
"""
Tinier SSD (v3) Face Detection Model for MAX78000.

v3 = v2 backbone topology + 3-anchor head at scale A + tuned anchor scales.
FPN deferred (didn't fit MAX78000 per-instance data memory at 224x168).
Small-face semantic gap to be closed via augmentation + focal loss + KD.
"""
from math import sqrt

import torch
import torch.nn.functional as F
from torch import nn

import ai8x
import utils.object_detection_utils as obj_detect_utils


class TinySSDBaseFaceV3(nn.Module):
    """
    Backbone -- identical structure and channel widths to v2 (Option D).
    12 layers, fire1+fire2 streaming for the 224x168 RGB input.

    Returns the four feature maps consumed by the detection heads:
        fire4_out  : 64 ch @ 56x42  -> det A (named backbone_conv4 in synthesis)
        fire9_out  : 48 ch @ 28x21  -> det B (named backbone_conv9)
        fire10_out : 48 ch @ 14x10  -> det C (named backbone_conv10)
        conv12_2_out: 16 ch @ 7x5   -> det D (named conv12_2)
    """

    def __init__(self, **kwargs):
        super().__init__()

        # Layers 0-2: streaming + first non-streaming (same as v2)
        self.fire1 = ai8x.FusedMaxPoolConv2dReLU(3, 16, 3, padding=1, bias=False)
        self.fire2 = ai8x.FusedMaxPoolConv2dReLU(16, 32, 3, padding=1, bias=False)
        self.fire3 = ai8x.FusedConv2dReLU(32, 64, 3, padding=1, bias=False)

        # Layer 3: det A backbone source
        self.fire4 = ai8x.FusedConv2dBNReLU(64, 64, 3, padding=1, **kwargs)

        # Layers 4-7: 28x21 stage (matches v2 widening at fire5/fire6/fire7)
        self.fire5 = ai8x.FusedMaxPoolConv2dBNReLU(64, 64, 3, padding=1, **kwargs)
        self.fire6 = ai8x.FusedConv2dBNReLU(64, 96, 3, padding=1, **kwargs)   # widen
        self.fire7 = ai8x.FusedConv2dBNReLU(96, 128, 3, padding=1, **kwargs)  # peak
        self.fire8 = ai8x.FusedConv2dBNReLU(128, 32, 3, padding=1, **kwargs)  # bottleneck

        # Layer 8: det B (no pool -- same as v2)
        self.fire9 = ai8x.FusedConv2dBNReLU(32, 48, 3, padding=1, **kwargs)

        # Layer 9: pool to det C resolution
        self.fire10 = ai8x.FusedMaxPoolConv2dBNReLU(48, 48, 3, padding=1, **kwargs)

        # Layers 10-11: 14x10 -> 7x5 aux
        self.conv12_1 = ai8x.FusedConv2dBNReLU(48, 24, 3, padding=1, **kwargs)
        self.conv12_2 = ai8x.FusedMaxPoolConv2dBNReLU(24, 16, 3, padding=1, **kwargs)

    def forward(self, image):
        out = self.fire1(image)            # (N, 16, 112, 84)
        out = self.fire2(out)              # (N, 32, 56, 42)
        out = self.fire3(out)              # (N, 64, 56, 42)

        fire4_out = self.fire4(out)        # (N, 64, 56, 42)  -> det A

        out = self.fire5(fire4_out)        # (N, 64, 28, 21)
        out = self.fire6(out)              # (N, 96, 28, 21)
        out = self.fire7(out)              # (N, 128, 28, 21)
        out = self.fire8(out)              # (N, 32, 28, 21)
        fire9_out = self.fire9(out)        # (N, 48, 28, 21)  -> det B

        fire10_out = self.fire10(fire9_out)  # (N, 48, 14, 10) -> det C

        out = self.conv12_1(fire10_out)    # (N, 24, 14, 10)
        conv12_2_out = self.conv12_2(out)  # (N, 16, 7, 5)    -> det D

        return fire4_out, fire9_out, fire10_out, conv12_2_out


class PredictionConvolutionsV3(nn.Module):
    """
    Four detection scales, each (loc, cl) pair is FusedConv2dBN.

    SEPARATE loc/cl heads -- v3's "combined" YOLO-style head was attempted but
    busted the per-proc kernel budget (760+12 > 768 on proc 16 due to head_A
    needing 18 output channels). Separate heads stay under 768 because
    head_A's footprint splits across proc 0-7 (loc) and proc 8-11 (cl)
    without proc 12-17 picking up extra load.

    Scale A (56x42, 64-ch fire4 input) has 3 anchors per location.
    Scales B/C/D keep 2 anchors as in v2.
    """

    def __init__(self, n_classes, **kwargs):
        super().__init__()
        self.n_classes = n_classes
        self.n_boxes = {'A': 3, 'B': 2, 'C': 2, 'D': 2}

        # Channel widths at the head inputs (must match backbone outputs):
        #   A: 64 ch (fire4), B: 48 ch (fire9),
        #   C: 48 ch (fire10), D: 16 ch (conv12_2)
        self.loc_A = ai8x.FusedConv2dBN(64, self.n_boxes['A'] * 4, 3, padding=1, **kwargs)
        self.loc_B = ai8x.FusedConv2dBN(48, self.n_boxes['B'] * 4, 3, padding=1, **kwargs)
        self.loc_C = ai8x.FusedConv2dBN(48, self.n_boxes['C'] * 4, 3, padding=1, **kwargs)
        self.loc_D = ai8x.FusedConv2dBN(16, self.n_boxes['D'] * 4, 3, padding=1, **kwargs)

        self.cl_A = ai8x.FusedConv2dBN(64, self.n_boxes['A'] * n_classes,
                                       3, padding=1, **kwargs)
        self.cl_B = ai8x.FusedConv2dBN(48, self.n_boxes['B'] * n_classes,
                                       3, padding=1, **kwargs)
        self.cl_C = ai8x.FusedConv2dBN(48, self.n_boxes['C'] * n_classes,
                                       3, padding=1, **kwargs)
        self.cl_D = ai8x.FusedConv2dBN(16, self.n_boxes['D'] * n_classes,
                                       3, padding=1, **kwargs)

        self._init_conv2d()

    def _init_conv2d(self):
        for c in self.children():
            if isinstance(c, nn.Conv2d):
                nn.init.xavier_uniform_(c.weight)
                if c.bias is not None:
                    nn.init.constant_(c.bias, 0.)

    def forward(self, fire4_out, fire9_out, fire10_out, conv12_2_out):
        batch_size = fire4_out.size(0)

        def flat_loc(t):
            return t.permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 4)

        def flat_cl(t):
            return (t.permute(0, 2, 3, 1).contiguous()
                    .view(batch_size, -1, self.n_classes))

        l_A = flat_loc(self.loc_A(fire4_out))
        l_B = flat_loc(self.loc_B(fire9_out))
        l_C = flat_loc(self.loc_C(fire10_out))
        l_D = flat_loc(self.loc_D(conv12_2_out))

        c_A = flat_cl(self.cl_A(fire4_out))
        c_B = flat_cl(self.cl_B(fire9_out))
        c_C = flat_cl(self.cl_C(fire10_out))
        c_D = flat_cl(self.cl_D(conv12_2_out))

        # Concatenation order MUST match create_prior_boxes() order: A -> B -> C -> D
        locs = torch.cat([l_A, l_B, l_C, l_D], dim=1)
        classes_scores = torch.cat([c_A, c_B, c_C, c_D], dim=1)
        return locs, classes_scores


class TinierSSDFaceV3(nn.Module):
    """
    v3 face detector. See module docstring for architecture summary.
    """

    # 3 anchors at A (tiny -- include taller anchor for upright faces),
    # 2 anchors at B/C/D (same as v2).
    default_aspect_ratios = (
        (0.75, 0.90, 1.20),   # scale A : 56x42  -> 3 anchors
        (0.90, 0.75),         # scale B : 28x21  -> 2 anchors
        (0.90, 0.75),         # scale C : 14x10  -> 2 anchors
        (0.90, 0.75),         # scale D :  7x5   -> 2 anchors
    )

    def __init__(self, num_classes,
                 num_channels=3,  # pylint: disable=unused-argument
                 dimensions=(224, 168),  # pylint: disable=unused-argument
                 aspect_ratios=default_aspect_ratios,
                 device='cpu',
                 **kwargs):
        super().__init__()
        self.n_classes = num_classes

        self.base = TinySSDBaseFaceV3(**kwargs)
        self.pred_convs = PredictionConvolutionsV3(self.n_classes, **kwargs)

        self.device = device
        self.priors_cxcy = self.__class__.create_prior_boxes(
            aspect_ratios=aspect_ratios, device=self.device,
        )

    def forward(self, image):
        fire4_out, fire9_out, fire10_out, conv12_2_out = self.base(image)
        locs, classes_scores = self.pred_convs(
            fire4_out, fire9_out, fire10_out, conv12_2_out,
        )
        return locs, classes_scores

    @staticmethod
    def create_prior_boxes(aspect_ratios=default_aspect_ratios, device='cpu'):
        """
        Generate prior boxes in (cx, cy, w, h) normalised coordinates.
        Order MUST match PredictionConvolutionsV3.forward concatenation:
        A -> B -> C -> D.
        """
        fmap_dims = {
            'A': (56, 42), 'B': (28, 21), 'C': (14, 10), 'D': (7, 5),
        }
        # obj_scales tuned for WiderFace face-size distribution.
        # Input H = 224 px.  Face px size = scale * 224.
        # A : 0.08  -> 18 px        (10-25 px target band centre)
        # B : 0.18  -> 40 px        (25-55  px)
        # C : 0.35  -> 78 px        (55-110 px)
        # D : 0.65  -> 146 px       (110+   px)
        obj_scales = {'A': 0.08, 'B': 0.18, 'C': 0.35, 'D': 0.65}
        fmaps = ['A', 'B', 'C', 'D']

        if len(aspect_ratios) != len(fmaps):
            raise ValueError(
                f'aspect_ratios must be length {len(fmaps)}, got {len(aspect_ratios)}',
            )

        scale_aspect = dict(zip(fmaps, aspect_ratios))

        prior_boxes = []
        for fmap in fmaps:
            h_cells, w_cells = fmap_dims[fmap]
            for i in range(h_cells):
                for j in range(w_cells):
                    cx = (j + 0.5) / w_cells
                    cy = (i + 0.5) / h_cells
                    for ratio in scale_aspect[fmap]:
                        prior_boxes.append([
                            cx, cy,
                            obj_scales[fmap] * sqrt(ratio),
                            obj_scales[fmap] / sqrt(ratio),
                        ])

        prior_boxes = torch.tensor(prior_boxes, dtype=torch.float, device=device)
        prior_boxes.clamp_(0, 1)
        return prior_boxes

    def detect_objects(self, predicted_locs, predicted_scores,
                       min_score, max_overlap, top_k):
        """Decode + NMS (matches v2's implementation 1:1)."""
        batch_size = predicted_locs.size(0)
        n_priors = self.priors_cxcy.size(0)
        predicted_scores = F.softmax(predicted_scores, dim=2)

        all_images_boxes = []
        all_images_labels = []
        all_images_scores = []

        assert n_priors == predicted_locs.size(1) == predicted_scores.size(1)

        for i in range(batch_size):
            decoded_locs = obj_detect_utils.cxcy_to_xy(
                obj_detect_utils.gcxgcy_to_cxcy(predicted_locs[i], self.priors_cxcy))

            image_boxes = []
            image_labels = []
            image_scores = []

            for c in range(1, self.n_classes):
                class_scores = predicted_scores[i][:, c]
                score_above_min_score = class_scores > min_score
                n_above_min_score = score_above_min_score.sum().item()
                if n_above_min_score == 0:
                    continue
                class_scores = class_scores[score_above_min_score]
                class_decoded_locs = decoded_locs[score_above_min_score]

                class_scores, sort_ind = class_scores.sort(dim=0, descending=True)
                class_decoded_locs = class_decoded_locs[sort_ind]

                overlap = obj_detect_utils.find_jaccard_overlap(
                    class_decoded_locs, class_decoded_locs,
                )

                suppress = torch.zeros((n_above_min_score), dtype=torch.bool,
                                       device=self.device)

                for box in range(class_decoded_locs.size(0)):
                    if suppress[box]:
                        continue
                    suppress = torch.logical_or(suppress, overlap[box] > max_overlap)
                    suppress[box] = False

                image_boxes.append(class_decoded_locs[~suppress])
                image_labels.append(
                    torch.tensor((~suppress).sum().item() * [c],
                                 dtype=torch.long, device=self.device))
                image_scores.append(class_scores[~suppress])

            if len(image_boxes) == 0:
                image_boxes.append(torch.tensor([[0., 0., 1., 1.]],
                                                dtype=torch.float, device=self.device))
                image_labels.append(torch.tensor([0], dtype=torch.long,
                                                 device=self.device))
                image_scores.append(torch.tensor([0.], dtype=torch.float,
                                                 device=self.device))

            image_boxes = torch.cat(image_boxes, dim=0)
            image_labels = torch.cat(image_labels, dim=0)
            image_scores = torch.cat(image_scores, dim=0)
            n_objects = image_scores.size(0)

            if n_objects > top_k:
                image_scores, sort_ind = image_scores.sort(dim=0, descending=True)
                image_scores = image_scores[:top_k]
                image_boxes = image_boxes[sort_ind][:top_k]
                image_labels = image_labels[sort_ind][:top_k]

            all_images_boxes.append(image_boxes)
            all_images_labels.append(image_labels)
            all_images_scores.append(image_scores)

        return all_images_boxes, all_images_labels, all_images_scores


def ai85tinierssdfacev3(pretrained=False, **kwargs):
    """Constructs a Tinier SSD v3 face detector (v2 backbone + 3-anchor scale A)."""
    assert not pretrained
    return TinierSSDFaceV3(
        aspect_ratios=TinierSSDFaceV3.default_aspect_ratios, **kwargs,
    )


models = [
    {
        'name': 'ai85tinierssdfacev3',
        'min_input': 1,
        'dim': 2,
    },
]
