#
# MIT License
#
# Copyright (c) 2019 Sagar Vinodababu
# Portions Copyright (C) 2023 Maxim Integrated Products, Inc.
# Portions Copyright (C) 2026 (user extension — 352x256 grayscale)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction. THE SOFTWARE IS PROVIDED "AS IS".
#
# detect_objects function is adopted from
# https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Object-Detection
#
"""
Tinier SSD Face Detection - 352x256 GRAYSCALE (1-channel CHW input).

This is the ai85tinierssdface640 network at a SMALLER, CAMERA-COHERENT resolution.
Rationale: the MAX78000FTHR + OV7692 cannot capture a native 640-wide frame without
per-line shear (the 1:1 horizontal scaler jitters; coherence returns only at >=1.8x
downscale, i.e. width <= ~352). 352x256 was verified COHERENT on hardware (drain-only
row-corr 0.66, stable image, 256/256 lines, 0 overflow). 320x224 is the safer-margin
alternative. Anything square (e.g. 352x352) is WRONG: the OV7692 square-input scaler
gives only a 1.36x downscale -> torn, AND squaring distorts landscape WiderFace ~46%.

The ARCHITECTURE is byte-identical to ai85tinierssdface640 (same channels everywhere),
so a 352x256 checkpoint warm-starts FULLY from the 640 checkpoint -- every conv weight
(backbone + aux + heads) transfers by name+shape; only the input is smaller and the
head grids shrink. obj_scales/aspect_ratios are kept IDENTICAL to 640 because they are
NORMALIZED (resolution-independent): a face occupying X% of the frame has the same
normalized size at any resize target, so the loc/cls heads stay valid after transfer.

Backbone (input 256x480... no: 256x352 (H x W), 3 stem pools -> 32x44):
  fire1   1->16  pool   256x352 -> 128x176   (stream)
  fire2  16->32  pool   128x176 ->  64x88    (stream)
  fire3  32->32  pool    64x88  ->  32x44    (stream, procs 0-31)
  fire4  32->32          32x44   <- DET HEAD 0  (small faces)   scale 0.025  (procs 32-63)
  fire5  32->64  pool    32x44  ->  16x22
  fire6  64->64          16x22
  fire7  64->64          16x22
  fire8  64->32          16x22
  fire9  32->48          16x22    <- DET HEAD 1  (medium)        scale 0.055
  fire10 48->48  pool    16x22  ->   8x11      <- DET HEAD 2     scale 0.12
  conv12_1 48->24         8x11
  conv12_2 24->16 pool    8x11  ->   4x5       <- DET HEAD 3     scale 0.26

Prior box totals: 3,736 priors
  fire4:    32 x 44 x 2 = 2,816
  fire9:    16 x 22 x 2 =   704
  fire10:    8 x 11 x 2 =   176
  conv12_2:  4 x  5 x 2 =    40
"""
from math import sqrt

import torch
import torch.nn.functional as F
from torch import nn

import ai8x
import utils.object_detection_utils as obj_detect_utils


class TinySSDBaseFace352(nn.Module):
    """Grayscale 352x256 backbone. Produces fire4 / fire9 / fire10 head feats."""

    def __init__(self, num_channels=1, **kwargs):
        super().__init__()
        # streaming stem: 256x352 -> 32x44 (3 pools). Streaming layers are BN/bias-free.
        self.fire1 = ai8x.FusedMaxPoolConv2dReLU(num_channels, 16, 3, padding=1, bias=False)
        self.fire2 = ai8x.FusedMaxPoolConv2dReLU(16, 32, 3, padding=1, bias=False)
        self.fire3 = ai8x.FusedMaxPoolConv2dReLU(32, 32, 3, padding=1, bias=False)

        # head-0 producer at 32x44 (no pool). 32ch -> disjoint instance halves vs fire3.
        self.fire4 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, **kwargs)

        # 32x44 -> 16x22, widen, bottleneck
        self.fire5 = ai8x.FusedMaxPoolConv2dBNReLU(32, 64, 3, padding=1, **kwargs)
        self.fire6 = ai8x.FusedConv2dBNReLU(64, 64, 3, padding=1, **kwargs)
        self.fire7 = ai8x.FusedConv2dBNReLU(64, 64, 3, padding=1, **kwargs)
        self.fire8 = ai8x.FusedConv2dBNReLU(64, 32, 3, padding=1, **kwargs)

        # head-1 producer at 16x22 (no pool); head-2 producer at 8x11 (pool)
        self.fire9 = ai8x.FusedConv2dBNReLU(32, 48, 3, padding=1, **kwargs)
        self.fire10 = ai8x.FusedMaxPoolConv2dBNReLU(48, 48, 3, padding=1, **kwargs)

    def forward(self, image):
        out = self.fire1(image)              # (N, 16, 128, 176)
        out = self.fire2(out)                # (N, 32,  64,  88)
        out = self.fire3(out)                # (N, 32,  32,  44)
        fire4_feats = self.fire4(out)        # (N, 32,  32,  44)  <- head 0
        out = self.fire5(fire4_feats)        # (N, 64,  16,  22)  pool here
        out = self.fire6(out)                # (N, 64,  16,  22)
        out = self.fire7(out)                # (N, 64,  16,  22)
        out = self.fire8(out)                # (N, 32,  16,  22)
        fire9_feats = self.fire9(out)        # (N, 48,  16,  22)  <- head 1
        fire10_feats = self.fire10(fire9_feats)  # (N, 48, 8, 11) <- head 2
        return fire4_feats, fire9_feats, fire10_feats


class AuxiliaryConvolutions352(nn.Module):
    """conv12 path: 8x11 -> 4x5, produces head-3 feats."""

    def __init__(self, **kwargs):
        super().__init__()
        self.conv12_1 = ai8x.FusedConv2dBNReLU(48, 24, 3, padding=1, **kwargs)
        self.conv12_2 = ai8x.FusedMaxPoolConv2dBNReLU(24, 16, 3, padding=1, **kwargs)
        self.init_conv2d()

    def init_conv2d(self):
        for c in self.children():
            if isinstance(c, nn.Conv2d):
                nn.init.xavier_uniform_(c.weight)
                if c.bias is not None:
                    nn.init.constant_(c.bias, 0.)

    def forward(self, fire10_feats):
        out = self.conv12_1(fire10_feats)            # (N, 24, 8, 11)
        conv12_2_feats = self.conv12_2(out)          # (N, 16, 4,  5) <- head 3
        return conv12_2_feats


class PredictionConvolutions352(nn.Module):
    """Four-scale detection heads. Output channels are multiples of 4 (HWC align)."""

    N_BOXES = {'fire4': 2, 'fire9': 2, 'fire10': 2, 'conv12_2': 2}

    def __init__(self, n_classes, **kwargs):
        super().__init__()
        self.n_classes = n_classes
        nb = self.N_BOXES

        # Localisation heads -- 2 anchors x 4 = 8 channels each
        self.loc_fire4 = ai8x.FusedConv2dBN(32, nb['fire4'] * 4, kernel_size=3, padding=1, **kwargs)
        self.loc_fire9 = ai8x.FusedConv2dBN(48, nb['fire9'] * 4, kernel_size=3, padding=1, **kwargs)
        self.loc_fire10 = ai8x.FusedConv2dBN(48, nb['fire10'] * 4, kernel_size=3, padding=1, **kwargs)
        self.loc_conv12_2 = ai8x.FusedConv2dBN(16, nb['conv12_2'] * 4, kernel_size=3, padding=1, **kwargs)

        # Classification heads -- 2 anchors x n_classes (4ch for n_classes=2)
        self.cl_fire4 = ai8x.FusedConv2dBN(32, nb['fire4'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.cl_fire9 = ai8x.FusedConv2dBN(48, nb['fire9'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.cl_fire10 = ai8x.FusedConv2dBN(48, nb['fire10'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.cl_conv12_2 = ai8x.FusedConv2dBN(16, nb['conv12_2'] * n_classes, kernel_size=3, padding=1, **kwargs)

        self.init_conv2d()

    def init_conv2d(self):
        for c in self.children():
            if isinstance(c, nn.Conv2d):
                nn.init.xavier_uniform_(c.weight)
                if c.bias is not None:
                    nn.init.constant_(c.bias, 0.)

    def forward(self, fire4_feats, fire9_feats, fire10_feats, conv12_2_feats):
        batch_size = fire4_feats.size(0)

        l_fire4 = self.loc_fire4(fire4_feats).permute(0, 2, 3, 1).contiguous()
        l_fire4 = l_fire4.view(batch_size, -1, 4)            # (N, 2816, 4)
        l_fire9 = self.loc_fire9(fire9_feats).permute(0, 2, 3, 1).contiguous()
        l_fire9 = l_fire9.view(batch_size, -1, 4)            # (N, 704, 4)
        l_fire10 = self.loc_fire10(fire10_feats).permute(0, 2, 3, 1).contiguous()
        l_fire10 = l_fire10.view(batch_size, -1, 4)          # (N, 176, 4)
        l_conv12_2 = self.loc_conv12_2(conv12_2_feats).permute(0, 2, 3, 1).contiguous()
        l_conv12_2 = l_conv12_2.view(batch_size, -1, 4)      # (N, 40, 4)

        c_fire4 = self.cl_fire4(fire4_feats).permute(0, 2, 3, 1).contiguous()
        c_fire4 = c_fire4.view(batch_size, -1, self.n_classes)
        c_fire9 = self.cl_fire9(fire9_feats).permute(0, 2, 3, 1).contiguous()
        c_fire9 = c_fire9.view(batch_size, -1, self.n_classes)
        c_fire10 = self.cl_fire10(fire10_feats).permute(0, 2, 3, 1).contiguous()
        c_fire10 = c_fire10.view(batch_size, -1, self.n_classes)
        c_conv12_2 = self.cl_conv12_2(conv12_2_feats).permute(0, 2, 3, 1).contiguous()
        c_conv12_2 = c_conv12_2.view(batch_size, -1, self.n_classes)

        # order must match create_prior_boxes() iteration order
        locs = torch.cat([l_fire4, l_fire9, l_fire10, l_conv12_2], dim=1)
        classes_scores = torch.cat([c_fire4, c_fire9, c_fire10, c_conv12_2], dim=1)
        return (locs, classes_scores)


class TinierSSDFace352(nn.Module):
    """4-scale grayscale 352x256 SSD face detector for MAX78000 (camera-coherent res)."""

    # IDENTICAL to ai85tinierssdface640 -- the loc heads learned these anchors, so
    # they MUST stay matched for the full warm-start from the 640 checkpoint to hold.
    default_aspect_ratios = (
        (1.0, 0.75),    # fire4    -- small faces
        (1.0, 0.75),    # fire9    -- medium faces
        (1.0, 0.75),    # fire10   -- medium-large faces
        (1.0, 0.75),    # conv12_2 -- large faces
    )

    # NORMALIZED scales -- kept IDENTICAL to 640 (resolution-independent: a face that
    # is X% of the frame has the same normalized size at any resize target). This is
    # what lets the warm-started heads stay valid at the new resolution.
    obj_scales = {
        'fire4':    0.025,
        'fire9':    0.055,
        'fire10':   0.12,
        'conv12_2': 0.26,
    }

    # The ONLY resolution-dependent change vs 640: the head grids (input 256x352).
    fmap_dims = {
        'fire4':    (32, 44),
        'fire9':    (16, 22),
        'fire10':   (8, 11),
        'conv12_2': (4, 5),
    }

    def __init__(self, num_classes,
                 num_channels=1,  # pylint: disable=unused-argument
                 dimensions=(256, 352),  # pylint: disable=unused-argument
                 aspect_ratios=None,
                 device='cpu',
                 **kwargs):
        super().__init__()

        if aspect_ratios is None:
            aspect_ratios = self.default_aspect_ratios

        self.n_classes = num_classes
        self.device = device

        self.base = TinySSDBaseFace352(num_channels=num_channels, **kwargs)
        self.aux_convs = AuxiliaryConvolutions352(**kwargs)
        self.pred_convs = PredictionConvolutions352(self.n_classes, **kwargs)

        self.priors_cxcy = self.create_prior_boxes(aspect_ratios=aspect_ratios,
                                                   device=self.device)

    def forward(self, image):
        fire4_feats, fire9_feats, fire10_feats = self.base(image)
        conv12_2_feats = self.aux_convs(fire10_feats)
        locs, classes_scores = self.pred_convs(
            fire4_feats, fire9_feats, fire10_feats, conv12_2_feats
        )
        return locs, classes_scores

    @classmethod
    def create_prior_boxes(cls, aspect_ratios=None, device='cpu'):
        """Generate prior boxes for all 4 fmaps. Returns (3736, 4) (cx,cy,w,h)."""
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
        """Per-class NMS over decoded prior boxes."""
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


def ai85tinierssdface352(pretrained=False, **kwargs):
    """Factory used by ai8x-training's create_model() lookup."""
    assert not pretrained
    return TinierSSDFace352(aspect_ratios=TinierSSDFace352.default_aspect_ratios, **kwargs)


models = [
    {
        'name': 'ai85tinierssdface352',
        'min_input': 1,
        'dim': 2,
    }
]
