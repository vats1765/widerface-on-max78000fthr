#
# Portions Copyright (C) 2026 (user extension)
# Adapted from utils/kd_relationbased.py (Copyright Intel/ADI, Apache 2.0).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
""" Object Detection Knowledge Distillation Policy.

Mirrors RelationBasedKDPolicy structurally, but accepts tuple outputs
(locs, classes_scores) from both student and teacher, as produced by ai8x
SSD-style face detection models.

Distillation loss = w_loc * SmoothL1(student_locs, teacher_locs)
                  + w_cls * KL(softmax(s_cls/T), softmax(t_cls/T)) * T^2

Activated via the existing --kd-relationbased flag when --obj-detection is also set
(see train.py dispatch).
"""

from collections import namedtuple

import torch
import torch.nn.functional as F
from torch import nn

from distiller.policy import LossComponent, PolicyLoss, ScheduledTrainingPolicy

DistillationLossWeights = namedtuple('DistillationLossWeights',
                                     ['distill', 'student', 'teacher'])


class ObjectDetectionKDPolicy(ScheduledTrainingPolicy):
    """
    Object detection KD policy. Computes a composite distillation loss over
    SSD-style (locs, classes_scores) outputs.
    """

    def __init__(self, student_model, teacher_model,
                 loss_weights=DistillationLossWeights(0.5, 0.5, 0),
                 temperature=4.0,
                 loc_weight=1.0,
                 cls_weight=1.0,
                 act_mode_8bit=False):
        super().__init__()
        self.student = student_model
        self.teacher = teacher_model
        self.teacher_output = None
        self.student_output = None
        self.loss_wts = loss_weights
        self.T = temperature
        self.loc_weight = loc_weight
        self.cls_weight = cls_weight
        self.loc_loss_fn = nn.SmoothL1Loss(reduction="mean")
        self.act_mode_8bit = act_mode_8bit
        self.active = True

    def forward(self, *inputs):
        """Run student + teacher, cache both tuple outputs, return student's tuple."""
        if not self.active:
            return self.student(*inputs)

        with torch.no_grad():
            self.teacher_output = self.teacher(*inputs)

        out = self.student(*inputs)
        if self.act_mode_8bit and isinstance(out, torch.Tensor):
            out = out / 128.

        # Cache for the backward-pass hook. clone() per tensor in the tuple.
        if isinstance(out, tuple):
            self.student_output = tuple(o.clone() if isinstance(o, torch.Tensor) else o
                                        for o in out)
        else:
            self.student_output = out.clone()

        return out

    # pylint: disable=unused-argument
    def on_epoch_begin(self, model, zeros_mask_dict, meta, **kwargs):
        pass

    # pylint: disable=unused-argument
    def on_epoch_end(self, model, zeros_mask_dict, meta, **kwargs):
        pass

    # pylint: disable=unused-argument
    def before_backward_pass(self, model, epoch, minibatch_id, minibatches_per_epoch, loss,
                             zeros_mask_dict, optimizer=None):
        if self.student_output is None or self.teacher_output is None:
            raise RuntimeError(
                "ObjectDetectionKDPolicy: outputs were not cached. "
                "Call ObjectDetectionKDPolicy.forward() instead of model() directly."
            )

        s_locs, s_cls = self.student_output
        t_locs, t_cls = self.teacher_output

        # Localisation distillation: SmoothL1 on encoded box offsets
        loc_loss = self.loc_loss_fn(s_locs, t_locs)

        # Classification distillation: temperature-scaled KL divergence.
        # F.kl_div with reduction="batchmean" divides by batch size only, so the
        # raw value accumulates over all n_priors. Divide by n_priors to keep
        # cls_loss on the same scale as the GT MultiBoxLoss (~8-10).
        T = self.T
        n_priors = s_cls.size(1)
        log_p_s = F.log_softmax(s_cls / T, dim=-1)
        p_t = F.softmax(t_cls / T, dim=-1)
        cls_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (T * T) / n_priors

        distillation_loss = self.loc_weight * loc_loss + self.cls_weight * cls_loss
        overall_loss = (self.loss_wts.student * loss
                        + self.loss_wts.distill * distillation_loss)

        return PolicyLoss(
            overall_loss,
            [LossComponent('Distill Loss', distillation_loss),
             LossComponent('Distill Loc', loc_loss),
             LossComponent('Distill Cls', cls_loss)]
        )
