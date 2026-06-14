"""
Custom SSD Face Detection Model for MAX78000
============================================
Designed from scratch to respect MAX78000 hardware constraints:
  - 3x3 and 1x1 kernels only
  - BatchNorm folded before synthesis
  - 442KB weight budget
  - All ops supported by CNN accelerator

Architecture:
  Input: 3 x 224 x 168

  Backbone (CustomSSDBaseFace):
    conv1  MaxPool+Conv+ReLU      3  ->  8    112x84   (quick downsample, no BN)
    conv2  MaxPool+Conv+ReLU      8  -> 16     56x42   (quick downsample, no BN)
    conv3  Conv+BN+ReLU          16  -> 32     56x42
    conv4  Conv+BN+ReLU          32  -> 64     56x42
    conv5  MaxPool+Conv+BN+ReLU  64  -> 32     28x21   <- detection feature map 1
    conv6  MaxPool+Conv+BN+ReLU  32  -> 32     14x10   <- fed to AuxiliaryConvolutions

  AuxiliaryConvolutions (unchanged from TinierSSD):
    aux1   Conv+BN+ReLU          32  -> 16     14x10
    aux2   MaxPool+Conv+BN+ReLU  16  -> 16      7x5    <- detection feature map 2

  PredictionConvolutions (unchanged from TinierSSD):
    loc/cls heads on map1 (28x21) and map2 (7x5)

Weight budget:
  Backbone:  ~51k weights = ~51 KB
  Heads:     ~  6k weights = ~ 6 KB
  Total:     ~57 KB  (vs 275 KB for ai85tinierssdface)
"""

from math import sqrt
import torch
import torch.nn.functional as F
from torch import nn

import ai8x
import utils.object_detection_utils as obj_detect_utils


class CustomSSDBaseFace(nn.Module):
    """Custom lightweight backbone for face detection on MAX78000."""

    def __init__(self, **kwargs):
        super().__init__()

        # --- Stage 1: Rapid spatial downsampling (no BN, as in original fire1/fire2) ---
        # 3x224x168 -> 8x112x84
        self.conv1 = ai8x.FusedMaxPoolConv2dReLU(3, 8, 3, padding=1, bias=False)
        # 8x112x84 -> 16x56x42
        self.conv2 = ai8x.FusedMaxPoolConv2dReLU(8, 16, 3, padding=1, bias=False)

        # --- Stage 2: Feature extraction at 56x42 ---
        # 16x56x42 -> 32x56x42
        self.conv3 = ai8x.FusedConv2dBNReLU(16, 32, 3, padding=1, **kwargs)
        # 32x56x42 -> 64x56x42
        self.conv4 = ai8x.FusedConv2dBNReLU(32, 64, 3, padding=1, **kwargs)

        # --- Stage 3: First detection feature map ---
        # 64x56x42 -> 32x28x21  (MaxPool halves spatial dims)
        self.conv5 = ai8x.FusedMaxPoolConv2dBNReLU(64, 32, 3, padding=1, **kwargs)

        # --- Stage 4: Feature for auxiliary convolutions ---
        # 32x28x21 -> 32x14x10
        self.conv6 = ai8x.FusedMaxPoolConv2dBNReLU(32, 32, 3, padding=1, **kwargs)

    def forward(self, image):
        out = self.conv1(image)    # 8  x 112 x 84
        out = self.conv2(out)      # 16 x  56 x 42
        out = self.conv3(out)      # 32 x  56 x 42
        feat4 = self.conv4(out)    # 64 x  56 x 42  (batch_size reference)
        feat9 = self.conv5(feat4)  # 32 x  28 x 21  <- detection map 1
        feat10 = self.conv6(feat9) # 32 x  14 x 10  <- for aux convs

        # Return 4 values matching TinierSSDFace interface:
        # (batch_ref, ignored, detection_map_1, aux_input)
        return feat4, feat4, feat9, feat10


class AuxiliaryConvolutions(nn.Module):
    """
    Reduces 32x14x10 -> 16x7x5 for the second detection feature map.
    Identical to the original TinierSSD auxiliary convolutions.
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.conv12_1 = ai8x.FusedConv2dBNReLU(32, 16, 3, padding=1, **kwargs)
        self.conv12_2 = ai8x.FusedMaxPoolConv2dBNReLU(16, 16, 3, padding=1, **kwargs)
        self._init_weights()

    def _init_weights(self):
        for c in self.children():
            if isinstance(c, nn.Conv2d):
                nn.init.xavier_uniform_(c.weight)
                if c.bias is not None:
                    nn.init.constant_(c.bias, 0.)

    def forward(self, feat10):
        out = self.conv12_1(feat10)        # 16 x 14 x 10
        return self.conv12_2(out)          # 16 x  7 x  5


class PredictionConvolutions(nn.Module):
    """
    SSD prediction heads: outputs bounding box offsets and class scores
    for each prior box at each spatial location.
    Identical to the original TinierSSD prediction convolutions.
    """

    def __init__(self, n_classes, **kwargs):
        super().__init__()
        self.n_classes = n_classes

        n_boxes = {'feat9': 2, 'conv12_2': 2}  # 2 aspect ratios per location

        # Localisation heads (4 coords per prior box)
        self.loc_feat9 = ai8x.FusedConv2dBN(
            32, n_boxes['feat9'] * 4, kernel_size=3, padding=1, **kwargs)
        self.loc_conv12_2 = ai8x.FusedConv2dBN(
            16, n_boxes['conv12_2'] * 4, kernel_size=3, padding=1, **kwargs)

        # Classification heads (n_classes scores per prior box)
        self.cl_feat9 = ai8x.FusedConv2dBN(
            32, n_boxes['feat9'] * n_classes, kernel_size=3, padding=1, **kwargs)
        self.cl_conv12_2 = ai8x.FusedConv2dBN(
            16, n_boxes['conv12_2'] * n_classes, kernel_size=3, padding=1, **kwargs)

        self._init_weights()

    def _init_weights(self):
        for c in self.children():
            if isinstance(c, nn.Conv2d):
                nn.init.xavier_uniform_(c.weight)
                if c.bias is not None:
                    nn.init.constant_(c.bias, 0.)

    def forward(self, feat4, feat9, conv12_2_feats):
        batch_size = feat4.size(0)

        # Localisation predictions
        l_feat9 = self.loc_feat9(feat9)
        l_feat9 = l_feat9.permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 4)

        l_conv12_2 = self.loc_conv12_2(conv12_2_feats)
        l_conv12_2 = l_conv12_2.permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 4)

        # Class score predictions
        c_feat9 = self.cl_feat9(feat9)
        c_feat9 = c_feat9.permute(0, 2, 3, 1).contiguous().view(batch_size, -1, self.n_classes)

        c_conv12_2 = self.cl_conv12_2(conv12_2_feats)
        c_conv12_2 = c_conv12_2.permute(0, 2, 3, 1).contiguous().view(
            batch_size, -1, self.n_classes)

        locs = torch.cat([l_feat9, l_conv12_2], dim=1)
        classes_scores = torch.cat([c_feat9, c_conv12_2], dim=1)
        return locs, classes_scores


class CustomSSDFace(nn.Module):
    """
    Full custom SSD face detection model for MAX78000.
    Drop-in replacement for TinierSSDFace with a lighter backbone.
    """

    default_aspect_ratios = (
        (0.9, 0.75),
        (0.9, 0.75),
    )

    def __init__(self, num_classes,
                 num_channels=3,
                 dimensions=(168, 224),
                 aspect_ratios=default_aspect_ratios,
                 device='cpu',
                 **kwargs):
        super().__init__()

        self.n_classes = num_classes
        self.device = device

        self.base = CustomSSDBaseFace(**kwargs)
        self.aux_convs = AuxiliaryConvolutions(**kwargs)
        self.pred_convs = PredictionConvolutions(self.n_classes, **kwargs)

        self.priors_cxcy = self.__class__.create_prior_boxes(
            aspect_ratios=aspect_ratios, device=self.device)

    def forward(self, image):
        feat4, _, feat9, feat10 = self.base(image)
        conv12_2_feats = self.aux_convs(feat10)
        locs, classes_scores = self.pred_convs(feat4, feat9, conv12_2_feats)
        return locs, classes_scores

    @classmethod
    def create_prior_boxes(cls, aspect_ratios=default_aspect_ratios, device='cpu'):
        """
        Create prior (anchor) boxes. Identical logic to TinierSSDFace —
        same feature map sizes (28x21 and 7x5) and aspect ratios.
        """
        fmaps = ['feat9', 'conv12_2']
        fmap_dims = {'feat9': (28, 21), 'conv12_2': (7, 5)}
        obj_scales = {'feat9': 0.35715, 'conv12_2': 0.7143}

        if len(aspect_ratios) != len(fmaps):
            raise ValueError(f'aspect_ratios list must have length {len(fmaps)}')

        aspect_ratios_dict = {'feat9': aspect_ratios[0], 'conv12_2': aspect_ratios[1]}

        prior_boxes = []
        for k, fmap in enumerate(fmaps):
            h_cells, w_cells = fmap_dims[fmap]
            for i in range(h_cells):
                for j in range(w_cells):
                    cx = (j + 0.5) / w_cells
                    cy = (i + 0.5) / h_cells
                    for ratio in aspect_ratios_dict[fmap]:
                        prior_boxes.append([
                            cx,
                            cy,
                            obj_scales[fmap] * sqrt(ratio),
                            obj_scales[fmap] / sqrt(ratio),
                        ])

        prior_boxes = torch.FloatTensor(prior_boxes).to(device)
        prior_boxes.clamp_(0, 1)
        return prior_boxes

    def detect_objects(self, predicted_locs, predicted_scores, min_score, max_overlap, top_k):
        return obj_detect_utils.detect_objects(
            self, predicted_locs, predicted_scores, min_score, max_overlap, top_k)


def ai85customssdface(pretrained=False, **kwargs):
    """
    Constructs a custom lightweight SSD face detection model for MAX78000.
    Backbone has ~57KB weights vs ~275KB for ai85tinierssdface.
    """
    assert not pretrained
    return CustomSSDFace(
        aspect_ratios=CustomSSDFace.default_aspect_ratios,
        **kwargs
    )


models = [
    {
        'name': 'ai85customssdface',
        'min_input': 1,
        'dim': 2,
    }
]
