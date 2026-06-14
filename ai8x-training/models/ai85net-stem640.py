"""
Minimal conv+maxpool downsampling STEM for 640x480 RGB, to fit-check streaming
on the MAX78000 via ai8xize.py. 5 conv+pool layers: 640x480 -> 20x15.
First 3 layers stream (640->80); last 2 are normal.
"""
import torch.nn as nn
import ai8x


class AI85Stem640(nn.Module):
    def __init__(self, num_classes=None, num_channels=3, dimensions=(640, 480),
                 bias=False, **kwargs):
        super().__init__()
        # streaming stem (640x480 -> 80x60)
        self.l0 = ai8x.FusedMaxPoolConv2dReLU(num_channels, 16, 3, padding=1, bias=bias, **kwargs)
        self.l1 = ai8x.FusedMaxPoolConv2dReLU(16, 32, 3, padding=1, bias=bias, **kwargs)
        self.l2 = ai8x.FusedMaxPoolConv2dReLU(32, 32, 3, padding=1, bias=bias, **kwargs)
        # post-stream (80x60 -> 20x15)
        self.l3 = ai8x.FusedMaxPoolConv2dReLU(32, 64, 3, padding=1, bias=bias, **kwargs)
        self.l4 = ai8x.FusedMaxPoolConv2dReLU(64, 64, 3, padding=1, bias=bias, **kwargs)

    def forward(self, x):
        x = self.l0(x)
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        return x


def ai85netstem640(pretrained=False, **kwargs):
    assert not pretrained
    return AI85Stem640(**kwargs)


models = [
    {'name': 'ai85netstem640', 'min_input': 1, 'dim': 2},
]
