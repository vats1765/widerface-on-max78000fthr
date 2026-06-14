"""Overlay v2-baseline DETECTIONS (red, with score) vs GROUND TRUTH (green) on
WiderFace val images, using the validated QAT checkpoint (the 13.2% model).
Reuses eval_widerface_difficulty's QAT-correct build/load + detect_objects path."""
import sys, os, random
TR = "/home/vdixit/vdixit_max78k/ai8x-training"
sys.path.insert(0, TR); os.chdir(TR)
import torch
from PIL import Image, ImageDraw
import ai8x, devices as dev_mod
import eval_widerface_difficulty as E
from datasets.widerface import WiderFaceSSD

CKPT = "/home/vdixit/vdixit_max78k/v2_best_checkpoint/qat_best.pth.tar"
SCORE_TH = 0.20          # v2 is low-confidence on most faces; show top guesses >= 0.2
TOP_K = 15               # cap to the 15 highest-score boxes (avoid the 200-box flood)
NCOLS, NROWS, SCALE = 3, 2, 2

dev = torch.device("cpu")
ai8x.set_device(dev_mod.device("MAX78000"), simulate=False, round_avg=False, verbose=False)
model = E.build_model(dev, variant="v2")
model = E.load_checkpoint(model, CKPT, use_qat=True, torch_device=dev)
model.eval()

ds = WiderFaceSSD(root="datasets/widerface", split="val", min_face_h=0.0)  # 224x168
W, H = ds.TARGET_W, ds.TARGET_H
random.seed(5)

# pick readable tiles: 1..20 GT faces
cand = random.sample(range(len(ds)), 60)
idxs = []
for i in cand:
    n = len(ds[i][1][0])
    if 1 <= n <= 20:
        idxs.append(i)
    if len(idxs) == NCOLS * NROWS:
        break

tiles = []
with torch.no_grad():
    for i in idxs:
        img_t, (gt_xyxy, gt_lab) = ds[i]
        locs, scores = model(img_t.unsqueeze(0).to(dev))
        db, dl, dsc = model.detect_objects(locs, scores, min_score=SCORE_TH,
                                           max_overlap=0.5, top_k=TOP_K)
        db, dl, dsc = db[0], dl[0], dsc[0]
        keep = dl >= 1                      # drop background sentinel (label 0)
        db, dsc = db[keep], dsc[keep]
        pil = Image.fromarray((img_t.permute(1, 2, 0).numpy() * 255).astype("uint8"))
        pil = pil.resize((W * SCALE, H * SCALE))
        dr = ImageDraw.Draw(pil)
        for (x1, y1, x2, y2) in gt_xyxy.tolist():          # GT = green
            dr.rectangle([x1*W*SCALE, y1*H*SCALE, x2*W*SCALE, y2*H*SCALE],
                         outline=(0, 255, 0), width=1)
        for (x1, y1, x2, y2), s in zip(db.tolist(), dsc.tolist()):  # det = red
            dr.rectangle([x1*W*SCALE, y1*H*SCALE, x2*W*SCALE, y2*H*SCALE],
                         outline=(255, 40, 40), width=2)
            dr.text((x1*W*SCALE, max(0, y1*H*SCALE - 11)), f"{s:.2f}", fill=(255, 255, 0))
        dr.text((4, 4), f"#{i}  GT={len(gt_xyxy)}  top{TOP_K}@{SCORE_TH}={len(db)}",
                fill=(0, 255, 255))
        tiles.append(pil)

TW, TH, PAD = W*SCALE, H*SCALE, 12
grid = Image.new("RGB", (NCOLS*TW + (NCOLS+1)*PAD, NROWS*TH + (NROWS+1)*PAD), (30, 30, 30))
for k, t in enumerate(tiles):
    r, c = divmod(k, NCOLS)
    grid.paste(t, (PAD + c*(TW+PAD), PAD + r*(TH+PAD)))
out = "/home/vdixit/vdixit_max78k/v2_detections.png"
grid.save(out)
print(f"saved {out}  ({grid.size[0]}x{grid.size[1]})  | green=GT  red=v2 det>= {SCORE_TH}")
print("tiles:", [(i, len(ds[i][1][0])) for i in idxs])
