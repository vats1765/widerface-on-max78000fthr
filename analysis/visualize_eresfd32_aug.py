"""Render REAL training samples from WiderFaceSSD160(augment=True) at 224x160 --
exactly what ai85eresfdlite32 will be fed -- with bounding boxes overlaid.
Shows the actual __getitem__ output (mosaic ~50%, SSD expand/crop, photometric,
CutOut), NOT a per-effect grid. Saves a grid PNG."""
import sys, random
from pathlib import Path
import torch
from PIL import Image, ImageDraw

TRAIN_DIR = Path("/home/vdixit/vdixit_max78k/ai8x-training")
sys.path.insert(0, str(TRAIN_DIR))
import torchvision.transforms as T  # noqa: E402
import datasets.widerface as wf  # noqa: E402
from datasets.widerface import WiderFaceSSD160  # noqa: E402

# LOCAL-ONLY workaround: this venv's numpy/torchvision combo crashes on
# ColorJitter's HUE step (np.uint8 of a negative int). Drop hue for the preview
# (keep brightness/contrast/saturation). The real pipeline on Kaggle is unchanged.
wf._COLOR_JITTER = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.0)

random.seed(3)
torch.manual_seed(3)

# Match the TUNED widerface_aug_160 loader: expand OFF, mosaic 0.3, crop 0.5.
ds = WiderFaceSSD160(root=str(TRAIN_DIR / "datasets/widerface"),
                     split="train", augment=True,
                     mosaic_prob=0.3, expand_prob=0.0, crop_prob=0.5, blur_aug=False)
print(f"dataset: {len(ds)} train imgs, target {ds.TARGET_W}x{ds.TARGET_H} (WxH), "
      f"mosaic_prob={ds.mosaic_prob}")

NCOLS, NROWS = 3, 2          # fewer tiles, rendered larger for legibility
SCALE = 2                    # upscale each 224x160 tile 2x so faces are visible
N = NCOLS * NROWS
PAD = 12
idxs = random.sample(range(len(ds)), N)

W, H = ds.TARGET_W, ds.TARGET_H
tiles = []
for i in idxs:
    img_t, (boxes_xy, labels) = ds[i]              # img_t [3,224,160] in [0,1]
    pil = Image.fromarray((img_t.permute(1, 2, 0).numpy() * 255).astype("uint8"))
    pil = pil.resize((W * SCALE, H * SCALE))       # nearest-ish upscale for viewing
    dr = ImageDraw.Draw(pil)
    for (x1, y1, x2, y2) in boxes_xy.tolist():
        dr.rectangle([x1 * W * SCALE, y1 * H * SCALE, x2 * W * SCALE, y2 * H * SCALE],
                     outline=(0, 255, 0), width=2)
    dr.text((4, 4), f"#{i}  {len(boxes_xy)} faces", fill=(255, 255, 0))
    tiles.append(pil)

TW, TH = W * SCALE, H * SCALE
grid = Image.new("RGB", (NCOLS * TW + (NCOLS + 1) * PAD,
                         NROWS * TH + (NROWS + 1) * PAD), (30, 30, 30))
for k, t in enumerate(tiles):
    r, c = divmod(k, NCOLS)
    grid.paste(t, (PAD + c * (TW + PAD), PAD + r * (TH + PAD)))

out = Path("/home/vdixit/vdixit_max78k/eresfd32_aug_samples.png")
grid.save(out)
print(f"saved {out}  ({grid.size[0]}x{grid.size[1]})")
print("faces/sample:", [len(ds[i][1][0]) for i in idxs])
