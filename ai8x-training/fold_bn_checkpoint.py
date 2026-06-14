"""
Fold BatchNorm layers into conv weights and save a new checkpoint.
Run from the ai8x-training directory with the ai8x-training virtualenv active.
"""
import sys
import torch

import importlib.util
sys.path.insert(0, '.')
import ai8x

spec = importlib.util.spec_from_file_location(
    'ai85net_tinierssd_face',
    'models/ai85net-tinierssd-face.py'
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
TinierSSDFace = mod.TinierSSDFace

INPUT = 'logs/2026.05.24-181400/best.pth.tar'
OUTPUT = 'logs/2026.05.24-181400/best_bn_folded.pth.tar'

ai8x.set_device(85, simulate=False, round_avg=False)

model = TinierSSDFace(
    num_classes=2,
    aspect_ratios=TinierSSDFace.default_aspect_ratios,
    bias=True,
    device='cpu',
)

ckpt = torch.load(INPUT, map_location='cpu')
state = ckpt.get('state_dict', ckpt)
model.load_state_dict(state, strict=True)

ai8x.fuse_bn_layers(model)

new_state = model.state_dict()
# Confirm no BN weights remain
bn_keys = [k for k in new_state if '.bn.' in k]
if bn_keys:
    print('WARNING: BN keys still present:', bn_keys)
else:
    print('BN folded successfully — no .bn. keys in state dict')

save_ckpt = {
    'state_dict': new_state,
    'epoch': ckpt.get('epoch', 0),
    'arch': ckpt.get('arch', 'ai85tinierssdface'),
}
torch.save(save_ckpt, OUTPUT)
print(f'Saved: {OUTPUT}')
