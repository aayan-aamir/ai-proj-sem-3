"""Weakly-labelled crops from a scripted exam take (use ONLY the tuning take, never the test take).

The exam script tells us what each student was doing, so the CNN can also learn what NORMAL writing looks like
in the exam setting (calibration poses alone do not cover it):
  turn event  -> left/right (direction towards the neighbour), lean event -> lean, under-desk event -> down,
  frames >= 2 s away from every scripted event -> down (students are writing),
  innocent and reach events -> skipped (ambiguous).
    python extract_weak_crops.py --take E-A --rois rois_A_loose.json
"""
import argparse, os
import numpy as np
from common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--rois", default="rois.json")
    ap.add_argument("--name", default="weak.npz")
    a = ap.parse_args()
    tdir = take_dir(a.root, a.take)
    video = os.path.join(tdir, "video.mp4")
    rois = load_rois(a.rois); S = len(rois["seats"])
    ev = load_gt(tdir)
    t0 = get_t0(tdir, video)
    X, y, seat, ts = [], [], [], []
    for t, gray, _ in sample_frames(video):
        tc = t - t0
        if tc < 2:
            continue
        for s in range(S):
            lab = None
            near = any(e["t0"] - 2 <= tc <= e["t1"] + 2 and (e["seat"] == s or e["target"] == s) for e in ev)
            for e in ev:
                if e["seat"] == s and e["t0"] + 1 <= tc <= e["t1"] - 0.5:
                    if e["kind"] == "T":
                        lab = "left" if e["target"] > s else "right"      # towards image-right = the student's LEFT
                    elif e["kind"] == "L":
                        lab = "lean"
                    elif e["kind"] == "U":
                        lab = "down"
            if lab is None and not near:
                lab = "down"
            if lab is not None:
                X.append(crop_seat(gray, rois["seats"][s])); y.append(CLASSES.index(lab)); seat.append(s); ts.append(tc)
    np.savez_compressed(os.path.join(tdir, a.name), X=np.array(X, np.uint8), y=np.array(y), seat=np.array(seat), t=np.array(ts))
    print(a.take, "weak crops:", len(X), "per class:", np.bincount(y, minlength=5).tolist())


if __name__ == "__main__":
    main()
