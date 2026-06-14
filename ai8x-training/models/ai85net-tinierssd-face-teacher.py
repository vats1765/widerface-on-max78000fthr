#
# MIT License
#
# Copyright (c) 2019 Sagar Vinodababu
# Portions Copyright (C) 2023 Maxim Integrated Products, Inc.
# Portions Copyright (C) 2026 (user extension — KD teacher)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction. THE SOFTWARE IS PROVIDED "AS IS".
#
# detect_objects function adopted from
# https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Object-Detection
#
"""
Tinier SSD Face Detection - KD TEACHER (bigger sibling of v2).

Purpose: a wide+deep teacher (~3.2M params) for distilling into the 0.35M-param
v2 student via utils/kd_objectdetection.ObjectDetectionKDPolicy.

CRITICAL invariant: this network MUST produce the SAME output shape as v2 --
(N, 6230, 4) locs and (N, 6230, n_classes) scores -- because the OD KD policy
computes SmoothL1(s_locs, t_locs) and KL(s_cls, t_cls) ELEMENT-WISE. That means
identical prior layout: same 4 detection scales at the same spatial dims
(56x42 / 28x21 / 14x10 / 7x5), same 2 anchors/cell, same obj_scales,
aspect_ratios, fmap iteration order and n_classes as
models/ai85net-tinierssd-face-v2.py. create_prior_boxes() / detect_objects() and
all the per-scale constants are copied VERBATIM from v2 so prior i of the teacher
== prior i of the student.

What differs from v2 (this is the "bigger sibling"): the backbone is much wider
and slightly deeper (extra conv per stage). The teacher is TRAINING-TIME ONLY --
it never runs on the MAX78000 -- so it is NOT bound by the 432 KiB kernel budget
or per-instance data-memory limits. It still uses ai8x layers (so it slots into
create_model and trains in FP32), hence kernel_size stays 3/1, padding 1,
groups=1 (no depthwise) -- those ai8x asserts apply at construction regardless.

The downsampling schedule (pools at fire1, fire2, fire5, fire10, conv12_2) is
preserved so the 4 detection feature maps land at exactly v2's spatial dims.
Extra non-pooling conv layers (fire3b, fire7b, conv12_1b) add depth without
shifting any detection-scale resolution.

Approx params: ~3.2M (vs v2 ~0.345M, ~9x), squarely in the target 3-5M "moderate
wide+deep" band -- big enough to lift the mAP ceiling, close enough to the tiny
student to distill cleanly (avoids the KD capacity-gap).
"""
from math import sqrt

import torch
import torch.nn.functional as F
from torch import nn

import ai8x
import utils.object_detection_utils as obj_detect_utils


class TeacherBase(nn.Module):
    """Wide + deep backbone. Same spatial schedule as v2, ~3x channels + depth."""

    def __init__(self, **kwargs):
        super().__init__()
        # Stage @112x84 / 56x42 (pools)
        self.fire1 = ai8x.FusedMaxPoolConv2dBNReLU(3, 32, 3, padding=1, **kwargs)   # ->112x84
        self.fire2 = ai8x.FusedMaxPoolConv2dBNReLU(32, 64, 3, padding=1, **kwargs)  # ->56x42
        # Stage @56x42 (detection scale 0)
        self.fire3 = ai8x.FusedConv2dBNReLU(64, 128, 3, padding=1, **kwargs)
        self.fire3b = ai8x.FusedConv2dBNReLU(128, 128, 3, padding=1, **kwargs)      # extra depth
        self.fire4 = ai8x.FusedConv2dBNReLU(128, 128, 3, padding=1, **kwargs)       # -> det head 0
        # Stage @28x21
        self.fire5 = ai8x.FusedMaxPoolConv2dBNReLU(128, 192, 3, padding=1, **kwargs)  # ->28x21
        self.fire6 = ai8x.FusedConv2dBNReLU(192, 256, 3, padding=1, **kwargs)
        self.fire7 = ai8x.FusedConv2dBNReLU(256, 256, 3, padding=1, **kwargs)
        self.fire7b = ai8x.FusedConv2dBNReLU(256, 256, 3, padding=1, **kwargs)      # extra depth
        self.fire8 = ai8x.FusedConv2dBNReLU(256, 128, 3, padding=1, **kwargs)
        self.fire9 = ai8x.FusedConv2dBNReLU(128, 128, 3, padding=1, **kwargs)       # -> det head 1
        # Stage @14x10 (detection scale 2)
        self.fire10 = ai8x.FusedMaxPoolConv2dBNReLU(128, 128, 3, padding=1, **kwargs)  # ->14x10 -> det head 2

    def forward(self, image):
        out = self.fire1(image)
        out = self.fire2(out)
        out = self.fire3(out)
        out = self.fire3b(out)
        fire4_feats = self.fire4(out)            # (N, 128, 56, 42)  -> det 0
        out = self.fire5(fire4_feats)
        out = self.fire6(out)
        out = self.fire7(out)
        out = self.fire7b(out)
        out = self.fire8(out)
        fire9_feats = self.fire9(out)            # (N, 128, 28, 21)  -> det 1
        fire10_feats = self.fire10(fire9_feats)  # (N, 128, 14, 10)  -> det 2
        return fire4_feats, fire9_feats, fire10_feats


class TeacherAux(nn.Module):
    """Aux path producing the 7x5 detection-scale-3 feature map."""

    def __init__(self, **kwargs):
        super().__init__()
        self.conv12_1 = ai8x.FusedConv2dBNReLU(128, 96, 3, padding=1, **kwargs)
        self.conv12_1b = ai8x.FusedConv2dBNReLU(96, 96, 3, padding=1, **kwargs)     # extra depth
        self.conv12_2 = ai8x.FusedMaxPoolConv2dBNReLU(96, 64, 3, padding=1, **kwargs)  # ->7x5
        self.init_conv2d()

    def init_conv2d(self):
        for c in self.children():
            if isinstance(c, nn.Conv2d):
                nn.init.xavier_uniform_(c.weight)
                if c.bias is not None:
                    nn.init.constant_(c.bias, 0.)

    def forward(self, fire10_feats):
        out = self.conv12_1(fire10_feats)
        out = self.conv12_1b(out)
        conv12_2_feats = self.conv12_2(out)      # (N, 64, 7, 5)  -> det 3
        return conv12_2_feats


class TeacherPredictionConvolutions(nn.Module):
    """Four-scale heads. OUTPUT channels match v2 exactly (2 anchors): 8 loc,
    n_classes*2 cls per scale -> identical n_priors and output shape."""

    N_BOXES = {'fire4': 2, 'fire9': 2, 'fire10': 2, 'conv12_2': 2}

    def __init__(self, n_classes, **kwargs):
        super().__init__()
        self.n_classes = n_classes
        nb = self.N_BOXES
        # Loc heads (input channels follow the wide backbone; output = 2*4 = 8)
        self.loc_fire4 = ai8x.FusedConv2dBN(128, nb['fire4'] * 4, kernel_size=3, padding=1, **kwargs)
        self.loc_fire9 = ai8x.FusedConv2dBN(128, nb['fire9'] * 4, kernel_size=3, padding=1, **kwargs)
        self.loc_fire10 = ai8x.FusedConv2dBN(128, nb['fire10'] * 4, kernel_size=3, padding=1, **kwargs)
        self.loc_conv12_2 = ai8x.FusedConv2dBN(64, nb['conv12_2'] * 4, kernel_size=3, padding=1, **kwargs)
        # Cls heads (output = 2 * n_classes)
        self.cl_fire4 = ai8x.FusedConv2dBN(128, nb['fire4'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.cl_fire9 = ai8x.FusedConv2dBN(128, nb['fire9'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.cl_fire10 = ai8x.FusedConv2dBN(128, nb['fire10'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.cl_conv12_2 = ai8x.FusedConv2dBN(64, nb['conv12_2'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.init_conv2d()

    def init_conv2d(self):
        for c in self.children():
            if isinstance(c, nn.Conv2d):
                nn.init.xavier_uniform_(c.weight)
                if c.bias is not None:
                    nn.init.constant_(c.bias, 0.)

    def forward(self, fire4_feats, fire9_feats, fire10_feats, conv12_2_feats):
        batch_size = fire4_feats.size(0)

        l_fire4 = self.loc_fire4(fire4_feats).permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 4)
        l_fire9 = self.loc_fire9(fire9_feats).permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 4)
        l_fire10 = self.loc_fire10(fire10_feats).permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 4)
        l_conv12_2 = self.loc_conv12_2(conv12_2_feats).permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 4)

        c_fire4 = self.cl_fire4(fire4_feats).permute(0, 2, 3, 1).contiguous().view(batch_size, -1, self.n_classes)
        c_fire9 = self.cl_fire9(fire9_feats).permute(0, 2, 3, 1).contiguous().view(batch_size, -1, self.n_classes)
        c_fire10 = self.cl_fire10(fire10_feats).permute(0, 2, 3, 1).contiguous().view(batch_size, -1, self.n_classes)
        c_conv12_2 = self.cl_conv12_2(conv12_2_feats).permute(0, 2, 3, 1).contiguous().view(batch_size, -1, self.n_classes)

        # Order MUST match create_prior_boxes() iteration order (== v2).
        locs = torch.cat([l_fire4, l_fire9, l_fire10, l_conv12_2], dim=1)
        classes_scores = torch.cat([c_fire4, c_fire9, c_fire10, c_conv12_2], dim=1)
        return (locs, classes_scores)


class TinierSSDFaceTeacher(nn.Module):
    """Wide+deep KD teacher. Prior layout / output shape identical to v2."""

    # Copied VERBATIM from v2 -- must stay in lockstep for prior alignment.
    default_aspect_ratios = (
        (1.0, 0.75),
        (1.0, 0.75),
        (1.0, 0.75),
        (1.0, 0.75),
    )
    obj_scales = {'fire4': 0.15, 'fire9': 0.30, 'fire10': 0.50, 'conv12_2': 0.75}
    fmap_dims = {'fire4': (56, 42), 'fire9': (28, 21), 'fire10': (14, 10), 'conv12_2': (7, 5)}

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
        self.base = TeacherBase(**kwargs)
        self.aux_convs = TeacherAux(**kwargs)
        self.pred_convs = TeacherPredictionConvolutions(self.n_classes, **kwargs)
        self.priors_cxcy = self.create_prior_boxes(aspect_ratios=aspect_ratios, device=self.device)

    def forward(self, image):
        fire4_feats, fire9_feats, fire10_feats = self.base(image)
        conv12_2_feats = self.aux_convs(fire10_feats)
        locs, classes_scores = self.pred_convs(fire4_feats, fire9_feats, fire10_feats, conv12_2_feats)
        return locs, classes_scores

    @classmethod
    def create_prior_boxes(cls, aspect_ratios=None, device='cpu'):
        """VERBATIM from v2: 4704 + 1176 + 280 + 70 = 6230 priors, (cx,cy,w,h)."""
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
                        prior_boxes.append([cx, cy, scale * sqrt(ratio), scale / sqrt(ratio)])
        prior_boxes = torch.tensor(prior_boxes, dtype=torch.float, device=device)
        prior_boxes.clamp_(0, 1)
        return prior_boxes

    def detect_objects(self, predicted_locs, predicted_scores, min_score, max_overlap, top_k):
        """VERBATIM from v2 -- per-class NMS over 6230 decoded priors."""
        batch_size = predicted_locs.size(0)
        n_priors = self.priors_cxcy.size(0)
        predicted_scores = F.softmax(predicted_scores, dim=2)
        all_images_boxes, all_images_labels, all_images_scores = [], [], []
        assert n_priors == predicted_locs.size(1) == predicted_scores.size(1)
        for i in range(batch_size):
            decoded_locs = obj_detect_utils.cxcy_to_xy(
                obj_detect_utils.gcxgcy_to_cxcy(predicted_locs[i], self.priors_cxcy))
            image_boxes, image_labels, image_scores = [], [], []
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
                overlap = obj_detect_utils.find_jaccard_overlap(class_decoded_locs, class_decoded_locs)
                suppress = torch.zeros((n_above_min_score), dtype=torch.bool, device=self.device)
                for box in range(class_decoded_locs.size(0)):
                    if suppress[box]:
                        continue
                    suppress = torch.logical_or(suppress, overlap[box] > max_overlap)
                    suppress[box] = False
                image_boxes.append(class_decoded_locs[~suppress])
                image_labels.append(torch.tensor((~suppress).sum().item() * [c],
                                                  dtype=torch.long, device=self.device))
                image_scores.append(class_scores[~suppress])
            if len(image_boxes) == 0:
                image_boxes.append(torch.tensor([[0., 0., 1., 1.]], dtype=torch.float, device=self.device))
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


def ai85tinierssdfaceteacher(pretrained=False, **kwargs):
    """Factory used by ai8x-training's create_model() lookup."""
    assert not pretrained
    return TinierSSDFaceTeacher(aspect_ratios=TinierSSDFaceTeacher.default_aspect_ratios, **kwargs)


models = [
    {
        'name': 'ai85tinierssdfaceteacher',
        'min_input': 1,
        'dim': 2,
    }
]
