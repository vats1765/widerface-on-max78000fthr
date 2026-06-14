#
# MIT License — Portions Copyright (C) 2026 (user extension)
# detect_objects adopted from
# https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Object-Detection
#
"""
EResFD-lite — MAX78000 face detector inspired by EResFD (arXiv 2204.01209).

EResFD's *philosophy* (standard conv, narrow channels, multi-scale FPN
aggregation, small anchors) fits the MAX78000; its *depth* (~80 conv layers, 6
scales, 6 FEMs) does NOT (32-layer limit). This is the trimmed-to-fit design from
report §16.4: a 4-scale, ≤48-channel standard-conv encoder + a SHALLOW top-down
FPN (ConvTranspose2d 2× upsample + ai8x.Add merge) + lite FEM on the two
small-face levels + 2-anchor heads. Target: 26 conv layers (<=32), ~315 KB
kernel (~71%), all <=48 ch (no weight-sharing penalty).

Input is (3, 224, 160): portrait kept, WIDTH 168->160 so every feature-map dim
halves cleanly for exact-2x ConvTranspose2d merges (160 -> 40/20/10/5; v2's 168
gives W=21/10.5 which breaks 2x upsampling). H 224 -> 56/28/14/7 is already clean.

Anchors target tiny faces (v2's weak Hard subset): obj_scales {0.071,0.143,
0.286,0.571} (16/32/64/128 px / 224) — the finest anchor (~16 px) is far smaller
than v2's 0.15 (~34 px). 2 anchors/cell (AR 1.0 + 0.8 ~= 1:1.25). 5950 priors.

NOTE: FPN-detector-on-MAX78000 feasibility is YELLOW until an ai8xize.py synthesis
pass confirms it (ADI's own FPN detector is MAX78002-only). The streaming stem
(no-BN FusedMaxPoolConv2dReLU) mirrors v2: 224x160 exceeds the first-layer CHW
data-memory cap and must stream.
"""
from math import sqrt

import torch
import torch.nn.functional as F
from torch import nn

import ai8x
import utils.object_detection_utils as obj_detect_utils


class EResFDLite32(nn.Module):
    """4-scale standard-conv detector with a shallow top-down FPN."""

    # 4 detection scales. LANDSCAPE frame 224x160 (W=224, H=160) -> fmaps are
    # (H/4,W/4) etc = (h_cells, w_cells). Transpose of the old portrait dims; data
    # memory is identical (H*W transpose-invariant) so the fit is unchanged.
    fmap_dims = {'p2': (40, 56), 'p3': (20, 28), 'p4': (10, 14), 'p5': (5, 7)}
    # Small anchors (EResFD-style). Finest ~11 px tall (0.071*160) targets tiny faces.
    obj_scales = {'p2': 0.071, 'p3': 0.143, 'p4': 0.286, 'p5': 0.571}
    # LANDSCAPE re-tune: faces normalize to ~0.54 aspect in a 224x160 frame (same as
    # the 640 landscape model), so anchors must be TALL -> (0.75, 0.48), not (1.0,0.8).
    default_aspect_ratios = ((0.75, 0.48), (0.75, 0.48), (0.75, 0.48), (0.75, 0.48))
    N_BOXES = 2  # anchors per cell

    def __init__(self, num_classes,
                 num_channels=3,  # pylint: disable=unused-argument
                 dimensions=(224, 160),  # (W, H) LANDSCAPE; pylint: disable=unused-argument
                 aspect_ratios=None,
                 device='cpu',
                 bias=True,
                 **kwargs):
        super().__init__()
        if aspect_ratios is None:
            aspect_ratios = self.default_aspect_ratios
        self.n_classes = num_classes
        self.device = device
        nb = self.N_BOXES

        # ---- Encoder (streaming stem has NO BN). ALL maps <=32ch so each fits
        # 32 processors -> enables a disjoint two-bank split (procs 0-31 / 32-63),
        # avoiding the per-processor weight-memory overflow the 48ch version hit. ----
        self.stem1 = ai8x.FusedMaxPoolConv2dReLU(3, 16, 3, padding=1, bias=False)      # ->112x80
        self.stem2 = ai8x.FusedMaxPoolConv2dReLU(16, 32, 3, padding=1, bias=False)     # ->56x40
        self.c2 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)    # C2 56x40 (s4)
        self.d3 = ai8x.FusedMaxPoolConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)  # ->28x20
        self.c3 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)    # C3 28x20 (s8)
        self.d4 = ai8x.FusedMaxPoolConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)  # ->14x10
        self.c4 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)    # C4 14x10 (s16)
        self.d5 = ai8x.FusedMaxPoolConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)  # C5 7x5 (s32)

        # ---- Shallow top-down FPN (common channel 32) ----
        self.lat_c2 = ai8x.FusedConv2dBNReLU(32, 32, 1, padding=0, bias=bias, **kwargs)  # unify C2->32
        self.up5 = ai8x.ConvTranspose2d(32, 32, 3, stride=2, padding=1, bias=bias, **kwargs)  # 7x5->14x10
        self.add4 = ai8x.Add()
        self.smooth4 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)
        self.up4 = ai8x.ConvTranspose2d(32, 32, 3, stride=2, padding=1, bias=bias, **kwargs)  # 14x10->28x20
        self.add3 = ai8x.Add()
        self.smooth3 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)
        self.up3 = ai8x.ConvTranspose2d(32, 32, 3, stride=2, padding=1, bias=bias, **kwargs)  # 28x20->56x40
        self.add2 = ai8x.Add()
        self.smooth2 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)
        self.smooth5 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)

        # ---- Lite FEM context on the two small-face levels ----
        self.fem2 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)
        self.fem3 = ai8x.FusedConv2dBNReLU(32, 32, 3, padding=1, bias=bias, **kwargs)

        # ---- Detection heads (loc: 2*4=8 ch, cls: 2*n_classes ch) ----
        self.loc_p2 = ai8x.FusedConv2dBN(32, nb * 4, 3, padding=1, bias=bias, **kwargs)
        self.loc_p3 = ai8x.FusedConv2dBN(32, nb * 4, 3, padding=1, bias=bias, **kwargs)
        self.loc_p4 = ai8x.FusedConv2dBN(32, nb * 4, 3, padding=1, bias=bias, **kwargs)
        self.loc_p5 = ai8x.FusedConv2dBN(32, nb * 4, 3, padding=1, bias=bias, **kwargs)
        self.cl_p2 = ai8x.FusedConv2dBN(32, nb * num_classes, 3, padding=1, bias=bias, **kwargs)
        self.cl_p3 = ai8x.FusedConv2dBN(32, nb * num_classes, 3, padding=1, bias=bias, **kwargs)
        self.cl_p4 = ai8x.FusedConv2dBN(32, nb * num_classes, 3, padding=1, bias=bias, **kwargs)
        self.cl_p5 = ai8x.FusedConv2dBN(32, nb * num_classes, 3, padding=1, bias=bias, **kwargs)

        self.init_conv2d()
        self.priors_cxcy = self.create_prior_boxes(aspect_ratios=aspect_ratios, device=self.device)

    def init_conv2d(self):
        for c in self.modules():
            if isinstance(c, nn.Conv2d):
                nn.init.xavier_uniform_(c.weight)
                if c.bias is not None:
                    nn.init.constant_(c.bias, 0.)

    def _head(self, loc_layer, cl_layer, feat, batch_size):
        loc = loc_layer(feat).permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 4)
        cls = cl_layer(feat).permute(0, 2, 3, 1).contiguous().view(batch_size, -1, self.n_classes)
        return loc, cls

    def forward(self, image):
        # Encoder
        x = self.stem1(image)
        x = self.stem2(x)
        c2 = self.c2(x)        # 56x40, 32
        x = self.d3(c2)
        c3 = self.c3(x)        # 28x20, 48
        x = self.d4(c3)
        c4 = self.c4(x)        # 14x10, 48
        c5 = self.d5(c4)       # 7x5,  48

        # Top-down FPN
        lc2 = self.lat_c2(c2)              # 56x40, 48
        p5 = self.smooth5(c5)             # 7x5
        p4 = self.smooth4(self.add4(c4, self.up5(c5)))   # 14x10
        p3 = self.smooth3(self.add3(c3, self.up4(p4)))   # 28x20
        p2 = self.smooth2(self.add2(lc2, self.up3(p3)))  # 56x40

        # FEM context (small-face levels)
        p2 = self.fem2(p2)
        p3 = self.fem3(p3)

        bs = image.size(0)
        l2, c2s = self._head(self.loc_p2, self.cl_p2, p2, bs)
        l3, c3s = self._head(self.loc_p3, self.cl_p3, p3, bs)
        l4, c4s = self._head(self.loc_p4, self.cl_p4, p4, bs)
        l5, c5s = self._head(self.loc_p5, self.cl_p5, p5, bs)

        # Order MUST match create_prior_boxes iteration (p2,p3,p4,p5)
        locs = torch.cat([l2, l3, l4, l5], dim=1)
        classes_scores = torch.cat([c2s, c3s, c4s, c5s], dim=1)
        return locs, classes_scores

    @classmethod
    def create_prior_boxes(cls, aspect_ratios=None, device='cpu'):
        if aspect_ratios is None:
            aspect_ratios = cls.default_aspect_ratios
        fmaps = list(cls.fmap_dims.keys())
        if len(aspect_ratios) != len(fmaps):
            raise ValueError(f'aspect_ratios should have length {len(fmaps)}')
        prior_boxes = []
        for fmap_idx, fmap in enumerate(fmaps):
            h_cells, w_cells = cls.fmap_dims[fmap]
            scale = cls.obj_scales[fmap]
            for i in range(h_cells):
                for j in range(w_cells):
                    cx = (j + 0.5) / w_cells
                    cy = (i + 0.5) / h_cells
                    for ratio in aspect_ratios[fmap_idx]:
                        prior_boxes.append([cx, cy, scale * sqrt(ratio), scale / sqrt(ratio)])
        prior_boxes = torch.tensor(prior_boxes, dtype=torch.float, device=device)
        prior_boxes.clamp_(0, 1)
        return prior_boxes

    def detect_objects(self, predicted_locs, predicted_scores, min_score, max_overlap, top_k):
        """VERBATIM from v2 — per-class NMS over decoded priors."""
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


def ai85eresfdlite32(pretrained=False, **kwargs):
    """Factory used by ai8x-training's create_model() lookup."""
    assert not pretrained
    return EResFDLite32(**kwargs)


models = [
    {
        'name': 'ai85eresfdlite32',
        'min_input': 1,
        'dim': 2,
    }
]
