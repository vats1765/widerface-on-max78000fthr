#
# MIT License
#
# Copyright (c) 2019 Sagar Vinodababu
# Portions Copyright (C) 2023 Maxim Integrated Products, Inc.
# Portions Copyright (C) 2026 (user extension — Phase A+B+C+D)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
# of the Software, and to permit persons to whom the Software is furnished to do
# so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
#
# detect_objects function is adopted from
# https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Object-Detection
#
"""
Tinier SSD Face Detection - v2 Option D (20 layers, 4 scales)

Architectural pivot: maxpool moved from fire9 to fire5. This puts fire6 / fire7
/ fire8 at 28x21 spatial resolution (not 56x42), which is what makes the
widened fire6 (96 ch) / fire7 (128 ch) FIT per-instance alongside the preserved
fire4 buffer. At 56x42 they wouldn't (see YAML header for byte math).

Detection-head scales:
  fire4    56x42 - small-face          scale 0.15
  fire9    28x21 - medium-face         scale 0.30
  fire10   14x10 - medium-large face   scale 0.50
  conv12_2  7x5  - large-face          scale 0.75

Backbone widening:
  fire6 64->96, fire7 96->128 (Phase A middle widening, now at 28x21)
  fire9/fire10 32->48 (Phase D aux-path widening)

Hardware constraint verification (MAX78000):
  - Per-instance data: worst moment fire7 compute = fire4 (0x24C0) + fire6 alive
    (0x1260) + fire7 writing (0x1260) = 0x4980 / 0x8000  fits.
  - Per-proc kernels at busiest proc (16): 732 / 768 (95%) fits.
  - Total kernel memory: ~344 KB / 432 KB (80%).

Prior box totals: 6,230 priors (was 5,950 in 3-scale; was 1,246 in original).
  fire4:    56 x 42 x 2 anchors = 4,704
  fire9:    28 x 21 x 2 anchors = 1,176
  fire10:   14 x 10 x 2 anchors =   280
  conv12_2:  7 x  5 x 2 anchors =    70
"""
from math import sqrt

import torch
import torch.nn.functional as F
from torch import nn

import ai8x
import utils.object_detection_utils as obj_detect_utils


class TinySSDBaseFaceV2(nn.Module):
    """
    Base convolutions — widened backbone middle (fire6/fire7) and aux path
    (fire9/fire10) for richer features. fire1+fire2 unchanged so existing
    streaming-mode synthesis config still applies.
    """

    def __init__(self, **kwargs):
        super().__init__()

        # fire1, fire2 unchanged -- streaming layers (no BN, biases-off)
        self.fire1 = ai8x.FusedMaxPoolConv2dReLU(3, 16, 3, padding=1, bias=False)
        self.fire2 = ai8x.FusedMaxPoolConv2dReLU(16, 32, 3, padding=1, bias=False)

        # Backbone middle -- fire3..fire8
        self.fire3 = ai8x.FusedConv2dBNReLU(32, 64, 3, padding=1, **kwargs)
        self.fire4 = ai8x.FusedConv2dBNReLU(64, 64, 3, padding=1, **kwargs)   # -> det head 0
        # Option D: fire5 HAS MAXPOOL (moved from fire9). Pooling here drops
        # spatial resolution to 28x21 for fire6..fire9, which is what makes
        # the widened fire6 (96 ch) / fire7 (128 ch) fit per-instance with the
        # preserved fire4 buffer (see YAML header for byte budget).
        self.fire5 = ai8x.FusedMaxPoolConv2dBNReLU(64, 64, 3, padding=1, **kwargs)
        # Widening: fire6 64->96, fire7 96->128 (multi-pass for >64 ch)
        self.fire6 = ai8x.FusedConv2dBNReLU(64, 96, 3, padding=1, **kwargs)
        self.fire7 = ai8x.FusedConv2dBNReLU(96, 128, 3, padding=1, **kwargs)
        self.fire8 = ai8x.FusedConv2dBNReLU(128, 32, 3, padding=1, **kwargs)

        # Aux path -- Phase D MIDDLE widening (48 ch instead of full 64).
        # Option D: fire9 has NO maxpool (was moved to fire5). fire9 input is
        # already 28x21 from fire5's pool, so it stays at 28x21.
        # fire10 keeps its maxpool (28x21 -> 14x10).
        self.fire9 = ai8x.FusedConv2dBNReLU(32, 48, 3, padding=1, **kwargs)
        self.fire10 = ai8x.FusedMaxPoolConv2dBNReLU(48, 48, 3, padding=1, **kwargs)

    def forward(self, image):
        """
        Returns 3 feature maps for detection heads (Option D spatial dims):
            fire4_feats:  (N, 64,  56, 42)   small-face scale (pre-pool)
            fire9_feats:  (N, 48,  28, 21)   medium-face scale
            fire10_feats: (N, 48,  14, 10)   medium-large face scale (also -> AuxConvs)
        """
        out = self.fire1(image)              # (N, 16, 112, 84)
        out = self.fire2(out)                # (N, 32, 56, 42)
        out = self.fire3(out)                # (N, 64, 56, 42)

        fire4_feats = self.fire4(out)        # (N, 64, 56, 42)  <- detection head 0

        out = self.fire5(fire4_feats)        # (N, 64, 28, 21)  <- maxpool happens here
        out = self.fire6(out)                # (N, 96, 28, 21)  <- widened (Phase A)
        out = self.fire7(out)                # (N, 128, 28, 21) <- widened (Phase A)
        out = self.fire8(out)                # (N, 32, 28, 21)  (bottleneck)

        fire9_feats = self.fire9(out)        # (N, 48, 28, 21)  <- no pool (already 28x21)
        fire10_feats = self.fire10(fire9_feats)  # (N, 48, 14, 10) <- maxpool here

        return fire4_feats, fire9_feats, fire10_feats


class AuxiliaryConvolutionsV2(nn.Module):
    """
    Higher-level feature generator — Phase D middle widening matches the
    backbone's 48-ch aux path. Output stays 16ch so conv12_2 detection head
    input is unchanged.
    """

    def __init__(self, **kwargs):
        super().__init__()
        # 48->24: takes widened fire10 features, halves channels
        self.conv12_1 = ai8x.FusedConv2dBNReLU(48, 24, 3, padding=1, **kwargs)
        # 24->16: narrows to original 16-ch output for the conv12_2 detection head
        self.conv12_2 = ai8x.FusedMaxPoolConv2dBNReLU(24, 16, 3, padding=1, **kwargs)
        self.init_conv2d()

    def init_conv2d(self):
        for c in self.children():
            if isinstance(c, nn.Conv2d):
                nn.init.xavier_uniform_(c.weight)
                if c.bias is not None:
                    nn.init.constant_(c.bias, 0.)

    def forward(self, fire10_feats):
        out = self.conv12_1(fire10_feats)             # (N, 32, 14, 10)
        conv12_2_feats = self.conv12_2(out)           # (N, 16, 7, 5)
        return conv12_2_feats


class PredictionConvolutionsV2(nn.Module):
    """
    Four-scale detection heads. All output channels are multiples of 4 for
    ai8x HWC alignment (per README "Concatenation rules").
    """

    # 2 anchors/cell x 4 (loc) and x n_classes (cls)
    # ARs chosen to cover: square (1.0) + tall portrait (0.75) faces.
    N_BOXES = {'fire4': 2, 'fire9': 2, 'fire10': 2, 'conv12_2': 2}

    def __init__(self, n_classes, **kwargs):
        super().__init__()
        self.n_classes = n_classes

        nb = self.N_BOXES

        # Localisation heads -- output: 2 anchors x 4 = 8 channels each
        self.loc_fire4 = ai8x.FusedConv2dBN(
            64, nb['fire4'] * 4, kernel_size=3, padding=1, **kwargs)
        self.loc_fire9 = ai8x.FusedConv2dBN(
            48, nb['fire9'] * 4, kernel_size=3, padding=1, **kwargs)
        self.loc_fire10 = ai8x.FusedConv2dBN(
            48, nb['fire10'] * 4, kernel_size=3, padding=1, **kwargs)
        self.loc_conv12_2 = ai8x.FusedConv2dBN(
            16, nb['conv12_2'] * 4, kernel_size=3, padding=1, **kwargs)

        # Classification heads -- output: 2 anchors x n_classes (4ch for n_classes=2)
        self.cl_fire4 = ai8x.FusedConv2dBN(
            64, nb['fire4'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.cl_fire9 = ai8x.FusedConv2dBN(
            48, nb['fire9'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.cl_fire10 = ai8x.FusedConv2dBN(
            48, nb['fire10'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.cl_conv12_2 = ai8x.FusedConv2dBN(
            16, nb['conv12_2'] * n_classes, kernel_size=3, padding=1, **kwargs)

        self.init_conv2d()

    def init_conv2d(self):
        for c in self.children():
            if isinstance(c, nn.Conv2d):
                nn.init.xavier_uniform_(c.weight)
                if c.bias is not None:
                    nn.init.constant_(c.bias, 0.)

    def forward(self, fire4_feats, fire9_feats, fire10_feats, conv12_2_feats):
        batch_size = fire4_feats.size(0)

        # ---- Locs ----
        l_fire4 = self.loc_fire4(fire4_feats).permute(0, 2, 3, 1).contiguous()
        l_fire4 = l_fire4.view(batch_size, -1, 4)        # (N, 4704, 4)

        l_fire9 = self.loc_fire9(fire9_feats).permute(0, 2, 3, 1).contiguous()
        l_fire9 = l_fire9.view(batch_size, -1, 4)        # (N, 1176, 4)

        l_fire10 = self.loc_fire10(fire10_feats).permute(0, 2, 3, 1).contiguous()
        l_fire10 = l_fire10.view(batch_size, -1, 4)      # (N, 280, 4)

        l_conv12_2 = self.loc_conv12_2(conv12_2_feats).permute(0, 2, 3, 1).contiguous()
        l_conv12_2 = l_conv12_2.view(batch_size, -1, 4)  # (N, 70, 4)

        # ---- Class scores ----
        c_fire4 = self.cl_fire4(fire4_feats).permute(0, 2, 3, 1).contiguous()
        c_fire4 = c_fire4.view(batch_size, -1, self.n_classes)

        c_fire9 = self.cl_fire9(fire9_feats).permute(0, 2, 3, 1).contiguous()
        c_fire9 = c_fire9.view(batch_size, -1, self.n_classes)

        c_fire10 = self.cl_fire10(fire10_feats).permute(0, 2, 3, 1).contiguous()
        c_fire10 = c_fire10.view(batch_size, -1, self.n_classes)

        c_conv12_2 = self.cl_conv12_2(conv12_2_feats).permute(0, 2, 3, 1).contiguous()
        c_conv12_2 = c_conv12_2.view(batch_size, -1, self.n_classes)

        # IMPORTANT: order must match create_prior_boxes() iteration order.
        locs = torch.cat([l_fire4, l_fire9, l_fire10, l_conv12_2], dim=1)
        classes_scores = torch.cat([c_fire4, c_fire9, c_fire10, c_conv12_2], dim=1)
        return (locs, classes_scores)


class TinierSSDFaceV2(nn.Module):
    """
    The TinierSSDFace v2 network -- 4-scale SSD with widened backbone for
    improved WiderFace performance on MAX78000.
    """
    # Per-feature-map aspect ratios (2 ARs/cell x 4 fmaps = 8 anchors per cell-position).
    # Excludes the AR=1.0-geometric-mean special case from prior-box generation so
    # output channel count stays a clean multiple of 4 (HWC alignment req per ai8x).
    default_aspect_ratios = (
        (1.0, 0.75),    # fire4    -- small faces
        (1.0, 0.75),    # fire9    -- medium faces
        (1.0, 0.75),    # fire10   -- medium-large faces
        (1.0, 0.75),    # conv12_2 -- large faces
    )

    # Per-fmap object scales (relative to input dimension). Tuned for face sizes:
    #   0.15 -> small        (~30 px tall in 224 input)
    #   0.30 -> medium       (~67 px)
    #   0.50 -> medium-large (~112 px)
    #   0.75 -> large        (~168 px)
    obj_scales = {
        'fire4':    0.15,
        'fire9':    0.30,
        'fire10':   0.50,
        'conv12_2': 0.75,
    }

    fmap_dims = {
        'fire4':    (56, 42),
        'fire9':    (28, 21),
        'fire10':   (14, 10),
        'conv12_2': (7, 5),
    }

    def __init__(self, num_classes,
                 num_channels=3,  # pylint: disable=unused-argument
                 dimensions=(168, 224),  # pylint: disable=unused-argument
                 aspect_ratios=None,
                 device='cpu',
                 **kwargs):
        super().__init__()

        if aspect_ratios is None:
            aspect_ratios = self.default_aspect_ratios

        self.n_classes = num_classes
        self.device = device

        self.base = TinySSDBaseFaceV2(**kwargs)
        self.aux_convs = AuxiliaryConvolutionsV2(**kwargs)
        self.pred_convs = PredictionConvolutionsV2(self.n_classes, **kwargs)

        self.priors_cxcy = self.create_prior_boxes(aspect_ratios=aspect_ratios,
                                                   device=self.device)

    def forward(self, image):
        fire4_feats, fire9_feats, fire10_feats = self.base(image)
        conv12_2_feats = self.aux_convs(fire10_feats)
        # fire10_feats fans out to BOTH aux_convs AND loc/cl_fire10 detection heads
        # (preserved at YAML offset 0x1E70 for in_sequences=backbone_conv10).
        locs, classes_scores = self.pred_convs(
            fire4_feats, fire9_feats, fire10_feats, conv12_2_feats
        )
        return locs, classes_scores

    @classmethod
    def create_prior_boxes(cls, aspect_ratios=None, device='cpu'):
        """
        Generate prior (anchor) boxes for all 4 feature maps.
        Returns: (n_priors, 4) tensor in (cx, cy, w, h) normalized format.

        n_priors = 4704 (fire4) + 1176 (fire9) + 280 (fire10) + 70 (conv12_2) = 6230
        """
        if aspect_ratios is None:
            aspect_ratios = cls.default_aspect_ratios

        fmaps = list(cls.fmap_dims.keys())
        if len(aspect_ratios) != len(fmaps):
            raise ValueError(f'aspect_ratios should have length {len(fmaps)} (one per fmap)')

        prior_boxes = []
        for fmap_idx, fmap in enumerate(fmaps):
            h_cells, w_cells = cls.fmap_dims[fmap]
            scale = cls.obj_scales[fmap]
            ars = aspect_ratios[fmap_idx]

            for i in range(h_cells):
                for j in range(w_cells):
                    cx = (j + 0.5) / w_cells
                    cy = (i + 0.5) / h_cells
                    for ratio in ars:
                        prior_boxes.append([cx, cy,
                                            scale * sqrt(ratio),
                                            scale / sqrt(ratio)])

        prior_boxes = torch.tensor(prior_boxes, dtype=torch.float, device=device)
        prior_boxes.clamp_(0, 1)
        return prior_boxes

    def detect_objects(self, predicted_locs, predicted_scores, min_score, max_overlap, top_k):
        """
        Identical structure to ai85tinierssdface -- per-class NMS over decoded prior
        boxes. Prior tensor size: 6230 (was 5950 in 3-scale v2; 1246 in original).
        """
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

                overlap = obj_detect_utils.find_jaccard_overlap(class_decoded_locs,
                                                                class_decoded_locs)
                suppress = torch.zeros((n_above_min_score), dtype=torch.bool, device=self.device)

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
                image_labels.append(torch.tensor([0], dtype=torch.long, device=self.device))
                image_scores.append(torch.tensor([0.], dtype=torch.float, device=self.device))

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


def ai85tinierssdfacev2(pretrained=False, **kwargs):
    """Factory used by ai8x-training's create_model() lookup."""
    assert not pretrained
    return TinierSSDFaceV2(aspect_ratios=TinierSSDFaceV2.default_aspect_ratios, **kwargs)


models = [
    {
        'name': 'ai85tinierssdfacev2',
        'min_input': 1,
        'dim': 2,
    }
]
