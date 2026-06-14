#
# MIT License
#
# Copyright (c) 2019 Sagar Vinodababu
# Portions Copyright (C) 2023 Maxim Integrated Products, Inc.
# Portions Copyright (C) 2026 (user extension — 640x480 grayscale)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction. THE SOFTWARE IS PROVIDED "AS IS".
#
# detect_objects function is adopted from
# https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Object-Detection
#
"""
Tinier SSD Face Detection - 640x480 GRAYSCALE (1-channel CHW input).

Why grayscale: only the INPUT layer is CHW on the MAX78000 (32768 px/proc), so a
1-channel 640x480 input (307200 px) streams through ONE processor's data instance
cleanly; all *intermediate* maps are HWC regardless, so color buys nothing for
faces. The win is 3x less input data + input compute vs RGB.

Resolution rationale: WiderFace median face is ~6 px at 224 input (61% below the
~8 px detection floor -> undetectable). At 640 the median face is ~17 px, clearing
the floor for the majority. Train AND deploy at 640 (OV7692 VGA camera native).

Backbone (one extra early pool vs the 224 v2: 640->80 over 3 pools):
  fire1   1->16  pool   640x480 -> 320x240   (stream)
  fire2  16->32  pool   320x240 -> 160x120   (stream)
  fire3  32->32  pool   160x120 ->  80x60    (stream, procs 0-31)
  fire4  32->32         80x60    <- DET HEAD 0  (small faces)   scale 0.04  (procs 32-63)
  fire5  32->64  pool   80x60   ->  40x30
  fire6  64->96         40x30
  fire7  96->128        40x30
  fire8 128->32         40x30
  fire9  32->48         40x30    <- DET HEAD 1  (medium)        scale 0.10
  fire10 48->48  pool   40x30   ->  20x15      <- DET HEAD 2    scale 0.25
  conv12_1 48->24       20x15
  conv12_2 24->16 pool  20x15   ->  10x7       <- DET HEAD 3    scale 0.55

Prior box totals: 12,740 priors
  fire4:    60 x 80 x 2 = 9,600
  fire9:    30 x 40 x 2 = 2,400
  fire10:   15 x 20 x 2 =   600
  conv12_2:  7 x 10 x 2 =   140
"""
from math import sqrt

import torch
import torch.nn.functional as F
from torch import nn

import ai8x
import utils.object_detection_utils as obj_detect_utils


class TinySSDBaseFace640(nn.Module):
    """Grayscale 640x480 backbone. Produces fire4 / fire9 / fire10 head feats."""

    def __init__(self, num_channels=1, **kwargs):
        super().__init__()
        # streaming stem: 640x480 -> 80x60 (3 pools)
        # Streaming layers are BN/bias-free (ai8x: "streaming + bias might not
        # function correctly"). All 3 stem pools stream, so none carry BN — matches
        # the v2 pattern (its streaming fire1/fire2 are plain FusedMaxPoolConv2dReLU).
        self.fire1 = ai8x.FusedMaxPoolConv2dReLU(num_channels, 16, 3, padding=1, bias=False)
        self.fire2 = ai8x.FusedMaxPoolConv2dReLU(16, 32, 3, padding=1, bias=False)
        self.fire3 = ai8x.FusedMaxPoolConv2dReLU(32, 32, 3, padding=1, bias=False)

        # head-0 producer at 60x80 (no pool). 32ch (NOT 64): at 60x80 every map is
        # 19200 B/instance in HWC, so fire3 and fire4 must occupy DISJOINT instance
        # halves (procs 0-31 vs 32-63) to coexist, and fire4's 60x80 head outputs
        # need the other half free. 64ch would use all instances -> head collision.
        self.fire4 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, **kwargs)

        # 60x80 -> 30x40, widen, bottleneck
        # fire6/fire7 kept at 64ch (NOT v2's 96/128): the 60x80 fire4 buffer is 2x
        # bigger at 640, so a widened 2-pass expansion buffer + preserved fire4 would
        # overflow the 32 KiB/instance shared between them. 64ch is single-pass.
        self.fire5 = ai8x.FusedMaxPoolConv2dBNReLU(32, 64, 3, padding=1, **kwargs)
        self.fire6 = ai8x.FusedConv2dBNReLU(64, 64, 3, padding=1, **kwargs)
        self.fire7 = ai8x.FusedConv2dBNReLU(64, 64, 3, padding=1, **kwargs)
        self.fire8 = ai8x.FusedConv2dBNReLU(64, 32, 3, padding=1, **kwargs)

        # head-1 producer at 40x30 (no pool); head-2 producer at 20x15 (pool)
        self.fire9 = ai8x.FusedConv2dBNReLU(32, 48, 3, padding=1, **kwargs)
        self.fire10 = ai8x.FusedMaxPoolConv2dBNReLU(48, 48, 3, padding=1, **kwargs)

    def forward(self, image):
        out = self.fire1(image)              # (N, 16, 240, 320)
        out = self.fire2(out)                # (N, 32, 120, 160)
        out = self.fire3(out)                # (N, 32,  60,  80)
        fire4_feats = self.fire4(out)        # (N, 64,  60,  80)  <- head 0
        out = self.fire5(fire4_feats)        # (N, 64,  30,  40)  pool here
        out = self.fire6(out)                # (N, 96,  30,  40)
        out = self.fire7(out)                # (N, 128, 30,  40)
        out = self.fire8(out)                # (N, 32,  30,  40)
        fire9_feats = self.fire9(out)        # (N, 48,  30,  40)  <- head 1
        fire10_feats = self.fire10(fire9_feats)  # (N, 48, 15, 20) <- head 2
        return fire4_feats, fire9_feats, fire10_feats


class AuxiliaryConvolutions640(nn.Module):
    """conv12 path: 20x15 -> 10x7, produces head-3 feats."""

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
        out = self.conv12_1(fire10_feats)            # (N, 24, 15, 20)
        conv12_2_feats = self.conv12_2(out)          # (N, 16,  7, 10) <- head 3
        return conv12_2_feats


class PredictionConvolutions640(nn.Module):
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
        l_fire4 = l_fire4.view(batch_size, -1, 4)            # (N, 9600, 4)
        l_fire9 = self.loc_fire9(fire9_feats).permute(0, 2, 3, 1).contiguous()
        l_fire9 = l_fire9.view(batch_size, -1, 4)            # (N, 2400, 4)
        l_fire10 = self.loc_fire10(fire10_feats).permute(0, 2, 3, 1).contiguous()
        l_fire10 = l_fire10.view(batch_size, -1, 4)          # (N, 600, 4)
        l_conv12_2 = self.loc_conv12_2(conv12_2_feats).permute(0, 2, 3, 1).contiguous()
        l_conv12_2 = l_conv12_2.view(batch_size, -1, 4)      # (N, 140, 4)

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


class TinierSSDFace640(nn.Module):
    """4-scale grayscale 640x480 SSD face detector for MAX78000."""

    # Aspect ratios = anchor normalized w/h (matching is in normalized space).
    # KEPT at (1.0, 0.75) -- the OLD anchors the deployed checkpoint trained with.
    # A 640-landscape re-tune to (0.75, 0.48) was tried (it improved the static
    # aspect-IoU match metric) but DID NOT help measured mAP, so it was reverted.
    # All shipped 640gray checkpoints (FP32 67/37/23, FP32-cont 68.5/40/25.3, and
    # the QAT model warm-started from them) use these (1.0, 0.75) anchors; the
    # loc heads learned them, so this MUST stay matched to the checkpoints.
    default_aspect_ratios = (
        (1.0, 0.75),    # fire4    -- small faces
        (1.0, 0.75),    # fire9    -- medium faces
        (1.0, 0.75),    # fire10   -- medium-large faces
        (1.0, 0.75),    # conv12_2 -- large faces
    )

    # scales relative to input dim (640). Re-tuned FOR 640 (NOT copied from H@224):
    # at 640 the median face is ~17 px and most faces clear the detection floor, so
    # H's cramped tiny cluster (13/67/112/168 px, with a 13->67 gap) is replaced by a
    # clean geometric x2.2 ladder matched to the head strides (8/16/32/64). Smallest
    # anchor (~16 px) sits at the median to catch the small-face bulk; the ladder
    # spreads coverage evenly up to ~166 px.
    obj_scales = {
        'fire4':    0.025,   # ~16 px   (stride 8,  small-face bulk)
        'fire9':    0.055,   # ~35 px   (stride 16)
        'fire10':   0.12,    # ~77 px   (stride 32)
        'conv12_2': 0.26,    # ~166 px  (stride 64, large faces)
    }

    fmap_dims = {
        'fire4':    (60, 80),
        'fire9':    (30, 40),
        'fire10':   (15, 20),
        'conv12_2': (7, 10),
    }

    def __init__(self, num_classes,
                 num_channels=1,  # pylint: disable=unused-argument
                 dimensions=(480, 640),  # pylint: disable=unused-argument
                 aspect_ratios=None,
                 device='cpu',
                 **kwargs):
        super().__init__()

        if aspect_ratios is None:
            aspect_ratios = self.default_aspect_ratios

        self.n_classes = num_classes
        self.device = device

        self.base = TinySSDBaseFace640(num_channels=num_channels, **kwargs)
        self.aux_convs = AuxiliaryConvolutions640(**kwargs)
        self.pred_convs = PredictionConvolutions640(self.n_classes, **kwargs)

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
        """Generate prior boxes for all 4 fmaps. Returns (12740, 4) (cx,cy,w,h)."""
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


def ai85tinierssdface640(pretrained=False, **kwargs):
    """Factory used by ai8x-training's create_model() lookup."""
    assert not pretrained
    return TinierSSDFace640(aspect_ratios=TinierSSDFace640.default_aspect_ratios, **kwargs)


models = [
    {
        'name': 'ai85tinierssdface640',
        'min_input': 1,
        'dim': 2,
    }
]
