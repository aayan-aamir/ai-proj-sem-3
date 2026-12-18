"""Cut labelled 64x64 grey crops of every seat from a pose take (C1, C3), using cues.csv for the labels.

    python extract_crops.py --take C1
"""
import argparse, os
import numpy as np
from common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--rois", default="rois.json")
    ap.add_argument("--name", default="crops.npz")
    ap.add_argument("--skip", type=float, default=3.0, help="seconds to drop at the start of each pose")
    a = ap.parse_args()
    tdir = take_dir(a.root, a.take)
    video = os.path.join(tdir, "video.mp4")
    rois = load_rois(a.rois)
    cues = [c for c in read_cues(os.path.join(tdir, "cues.csv")) if c["kind"] == "pose"]
    t0 = get_t0(tdir, video)
    X, y, seat, ts = [], [], [], []
    for t, gray, _ in sample_frames(video):
        tc = t - t0
        lab = None
        for c in cues:
            s, d = float(c["t_cue"]), float(c["duration"])
            if s + a.skip <= tc <= s + d:
                lab = CLASSES.index(c["label"])
        if lab is None:
            continue
        for i, s in enumerate(rois["seats"]):
            X.append(crop_seat(gray, s)); y.append(lab); seat.append(i); ts.append(tc)
    np.savez_compressed(os.path.join(tdir, a.name), X=np.array(X, np.uint8), y=np.array(y), seat=np.array(seat), t=np.array(ts))
    print(a.take, "crops:", len(X), "per class:", np.bincount(y, minlength=5).tolist())


if __name__ == "__main__":
    main()
