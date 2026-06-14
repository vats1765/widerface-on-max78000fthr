#!/usr/bin/env python3
"""Compute real WiderFace val statistics for the dataset-overview slide.

Parses wider_face_val_bbx_gt.txt + reads image dims, buckets faces by NORMALIZED
height (the same metric our eval uses: Easy>=0.05, Medium>=0.02, Hard=all), and
picks a few genuinely tough sample images. Writes /tmp/wf_stats.json.
"""
import os, json, statistics
from PIL import Image

ROOT = "/mnt/c/Users/Vatsal/WIDER_FACE"
GT = f"{ROOT}/wider_face_split/wider_face_val_bbx_gt.txt"
IMG = f"{ROOT}/WIDER_val/images"

# parse bbx_gt
images = []  # (path, [ (x,y,w,h,blur,expr,illum,invalid,occ,pose), ... ])
with open(GT) as f:
    lines = [l.rstrip("\n") for l in f]
i = 0
while i < len(lines):
    name = lines[i].strip(); i += 1
    if not name:
        continue
    n = int(lines[i].strip()); i += 1
    faces = []
    rows = max(n, 1)
    for _ in range(rows):
        parts = lines[i].split(); i += 1
        if len(parts) >= 4:
            x, y, w, h = (int(float(p)) for p in parts[:4])
            attrs = [int(float(p)) for p in parts[4:10]] if len(parts) >= 10 else [0]*6
            if n > 0 and w > 0 and h > 0:
                faces.append((x, y, w, h, *attrs))
    images.append((name, faces))

print(f"parsed {len(images)} val images")

# aggregate
all_h_norm = []          # normalized face height
all_face_px_native = []  # native px height
aspects_img = []         # img aspect w/h
faces_per_img = []
blur_n = occ_n = pose_n = invalid_n = illum_n = expr_n = 0
total_faces = 0
per_img = []  # (name, nfaces, median_face_px_native, img_w, img_h, frac_tiny)

for name, faces in images:
    p = f"{IMG}/{name}"
    try:
        with Image.open(p) as im:
            W, H = im.size
    except Exception:
        continue
    aspects_img.append(W / H)
    if not faces:
        faces_per_img.append(0); continue
    faces_per_img.append(len(faces))
    fpx = []
    tiny = 0
    for (x, y, w, h, blur, expr, illum, invalid, occ, pose) in faces:
        total_faces += 1
        hn = h / H
        all_h_norm.append(hn); all_face_px_native.append(h); fpx.append(h)
        if hn < 0.02: tiny += 1
        if blur > 0: blur_n += 1
        if occ > 0: occ_n += 1
        if pose == 1: pose_n += 1
        if invalid == 1: invalid_n += 1
        if illum == 1: illum_n += 1
        if expr == 1: expr_n += 1
    per_img.append((name, len(faces), statistics.median(fpx), W, H, tiny/len(faces)))

N = len(all_h_norm)
def pct(c): return 100.0*c/N

# buckets by normalized height (partition mirroring Easy>=.05 / Med>=.02 / Hard=all)
large = sum(1 for v in all_h_norm if v >= 0.05)
med   = sum(1 for v in all_h_norm if 0.02 <= v < 0.05)
tiny  = sum(1 for v in all_h_norm if v < 0.02)

# px-at-input thresholds: face_px = input_H * h_norm ; <8px
lt8_224 = sum(1 for v in all_h_norm if 224*v < 8)
lt8_640 = sum(1 for v in all_h_norm if 480*v < 8)

stats = {
    "n_images": len(images),
    "n_faces": total_faces,
    "faces_per_img_median": statistics.median(faces_per_img),
    "faces_per_img_max": max(faces_per_img),
    "median_face_px_native": statistics.median(all_face_px_native),
    "pct_landscape": 100.0*sum(1 for a in aspects_img if a > 1)/len(aspects_img),
    "median_img_aspect": statistics.median(aspects_img),
    "band_large_pct": pct(large),
    "band_med_pct": pct(med),
    "band_tiny_pct": pct(tiny),
    "band_large_n": large, "band_med_n": med, "band_tiny_n": tiny,
    "pct_lt8px_224": pct(lt8_224),
    "pct_lt8px_640": pct(lt8_640),
    "pct_blur": pct(blur_n), "pct_occluded": pct(occ_n),
    "pct_pose": pct(pose_n), "pct_illum": pct(illum_n),
    "pct_expr": pct(expr_n), "pct_invalid": pct(invalid_n),
}
print(json.dumps(stats, indent=2))

# pick tough samples (legible: cap face count so boxes are visible)
def by(name_filter, key, rev=True, cap=200, floor=0):
    cand = [r for r in per_img if floor <= r[1] <= cap]
    return sorted(cand, key=key, reverse=rev)[:6]

dense   = by("dense", lambda r: r[1], cap=120, floor=25)          # many faces but legible
tinyfac = by("tiny",  lambda r: r[5], cap=120, floor=15)          # high fraction of tiny faces
# medium legible single/few-face tough (occlusion etc.) -> pick mid counts with small median px
hardmid = sorted([r for r in per_img if 8 <= r[1] <= 40],
                 key=lambda r: r[2])[:6]

samples = {
    "dense": [{"name": r[0], "n": r[1], "med_px": r[2]} for r in dense],
    "tiny":  [{"name": r[0], "n": r[1], "tinyfrac": round(r[5],2)} for r in tinyfac],
    "hardmid": [{"name": r[0], "n": r[1], "med_px": r[2]} for r in hardmid],
}
stats["samples"] = samples
json.dump(stats, open("/tmp/wf_stats.json", "w"), indent=2)
print("\nDENSE:", [s["name"] for s in samples["dense"][:4]])
print("TINY:", [s["name"] for s in samples["tiny"][:4]])
print("HARDMID:", [(s["name"],s["n"],s["med_px"]) for s in samples["hardmid"][:4]])
print("\nwrote /tmp/wf_stats.json")
