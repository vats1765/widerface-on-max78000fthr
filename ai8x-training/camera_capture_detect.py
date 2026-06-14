#!/usr/bin/env python
"""
camera_capture_detect.py -- laptop side of the MAX78000FTHR face-detection demo.

The board (facedet640_capture firmware) grabs a 640x480 frame, 2x2-downsamples to
320x240 grayscale, and ships it over UART. This script receives the frame, upscales
it back to 640x480, runs the *real* 640gray model (FP32 68.5%-mAP weights) in PyTorch,
draws the detection boxes, and saves the annotated image to the laptop.

(On-device inference is blocked by the FIFO-streaming feed; running the same model
here on the board's real camera images is the reliable way to see its output.)

Run (in WSL, from ai8x-training/, with the FTHR attached via usbipd):
    python camera_capture_detect.py --port /dev/ttyACM0 --ckpt <best.pth.tar>
Test the model+overlay path WITHOUT the board (uses a WiderFace val image):
    python camera_capture_detect.py --test
"""
import argparse
import glob
import os
import time

import numpy as np
import torch

import ai8x
import devices as dev_mod
import eval_widerface_difficulty as E

OUT_W, OUT_H = 320, 240   # what the board sends
CNN_W, CNN_H = 640, 480   # what the model wants

DEFAULT_CKPT = "/mnt/c/Users/Vatsal/model_outputs/640gray_cont/best.pth.tar"
SAVE_DIR = "/mnt/c/Users/Vatsal/facedet_captures"


def load_model(ckpt):
    import importlib.util
    dev = dev_mod.device("MAX78000")
    ai8x.set_device(dev, simulate=False, round_avg=False, verbose=False)
    td = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # The repo eval lacks a '640gray' entry, so build the model directly (1-ch grayscale).
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "models", "ai85net-tinierssd-face-640gray.py")
    spec = importlib.util.spec_from_file_location("_m640", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    model = m.ai85tinierssdface640(num_classes=2, num_channels=1, device=str(td)).to(td)
    # Load the FP32 best checkpoint (no QAT/BN-fusion); strict=False reports mismatch.
    data = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = data.get("state_dict", data)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  [warn] {len(missing)} missing keys e.g. {missing[:3]}")
    if unexpected:
        print(f"  [warn] {len(unexpected)} unexpected keys e.g. {unexpected[:3]}")
    ai8x.update_model(model)
    model.eval()
    return model, td


def detect(model, td, gray640, min_score, max_overlap, top_k):
    """gray640: uint8 (480,640). Returns list of (x1,y1,x2,y2,score) in pixel coords."""
    x = torch.from_numpy(gray640).float().div(255.0)          # [0,1]
    x = x.unsqueeze(0).unsqueeze(0).to(td)                     # (1,1,480,640)
    with torch.no_grad():
        locs, scores = model(x)
    db, dl, ds = model.detect_objects(locs, scores, min_score=min_score,
                                      max_overlap=max_overlap, top_k=top_k)
    boxes, labels, sc = db[0], dl[0], ds[0]
    out = []
    for i in range(boxes.size(0)):
        if int(labels[i]) == 0:        # background / empty-fallback
            continue
        x1, y1, x2, y2 = boxes[i].tolist()
        if x2 <= x1 or y2 <= y1:
            continue
        out.append((x1 * CNN_W, y1 * CNN_H, x2 * CNN_W, y2 * CNN_H, float(sc[i])))
    return out


def annotate_and_save(gray640, dets, tag):
    os.makedirs(SAVE_DIR, exist_ok=True)
    try:
        import cv2
        disp = cv2.cvtColor(gray640, cv2.COLOR_GRAY2BGR)
        for (x1, y1, x2, y2, s) in dets:
            cv2.rectangle(disp, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(disp, f"{s:.2f}", (int(x1), max(0, int(y1) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        path = os.path.join(SAVE_DIR, f"capture_{tag}.png")
        cv2.imwrite(path, disp)
        return path, disp
    except ImportError:
        from PIL import Image, ImageDraw
        im = Image.fromarray(gray640).convert("RGB")
        d = ImageDraw.Draw(im)
        for (x1, y1, x2, y2, s) in dets:
            d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        path = os.path.join(SAVE_DIR, f"capture_{tag}.png")
        im.save(path)
        return path, None


def read_frame(ser):
    # sync on the ASCII header "F320x240\n", then read exactly OUT_W*OUT_H bytes
    while True:
        line = ser.readline()
        if not line:
            return None
        if line.strip().startswith(b"F%dx%d" % (OUT_W, OUT_H)):
            break
    need = OUT_W * OUT_H
    data = ser.read(need)
    if len(data) < need:
        return None
    small = np.frombuffer(data, dtype=np.uint8).reshape(OUT_H, OUT_W)
    return small


def upscale(small):
    try:
        import cv2
        return cv2.resize(small, (CNN_W, CNN_H), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        return np.array(__import__("PIL.Image", fromlist=["Image"]).Image
                        .fromarray(small).resize((CNN_W, CNN_H)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--max-overlap", type=float, default=0.45)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--test", action="store_true",
                    help="no board: run on a WiderFace val image to verify the pipeline")
    args = ap.parse_args()

    print(f"Loading 640gray model from {args.ckpt} ...")
    model, td = load_model(args.ckpt)
    print(f"Model ready on {td}. Saving annotated frames to {SAVE_DIR}/")

    if args.test:
        cands = sorted(glob.glob("datasets/widerface/val/images/*.jpg")) or \
                sorted(glob.glob("datasets/widerface/train/images/*.jpg"))
        from PIL import Image
        big = np.asarray(Image.open(cands[5]).convert("L").resize((CNN_W, CNN_H)))
        dets = detect(model, td, big, args.min_score, args.max_overlap, args.top_k)
        path, _ = annotate_and_save(big, dets, "test")
        print(f"[test] {len(dets)} face(s); saved {path}")
        for d in dets[:10]:
            print(f"   x1={d[0]:.0f} y1={d[1]:.0f} x2={d[2]:.0f} y2={d[3]:.0f} score={d[4]:.2f}")
        return

    import serial
    ser = serial.Serial(args.port, args.baud, timeout=15)
    print(f"Listening on {args.port} @ {args.baud} ... (Ctrl-C to stop)")
    n = 0
    while True:
        small = read_frame(ser)
        if small is None:
            print("  (no frame / short read; retrying)")
            continue
        big = upscale(small)
        dets = detect(model, td, big, args.min_score, args.max_overlap, args.top_k)
        path, disp = annotate_and_save(big, dets, f"{n:04d}")
        print(f"frame {n}: {len(dets)} face(s) -> {path}")
        n += 1
        if disp is not None:
            try:
                import cv2
                cv2.imshow("facedet640 (board camera)", disp)
                if cv2.waitKey(1) == 27:
                    break
            except Exception:
                pass


if __name__ == "__main__":
    main()
