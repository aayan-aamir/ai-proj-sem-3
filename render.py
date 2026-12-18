"""Annotated review video + printable flag list for one take.

    python render.py --take E-C
Needs results/<take>_scores.npz and results/<take>_flags.csv from evaluate.py. Writes results/<take>_annotated.mp4
"""
import argparse, os, csv
import numpy as np, cv2
from common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--rois", default="rois.json")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    tdir = take_dir(a.root, a.take)
    video = os.path.join(tdir, "video.mp4")
    rois = load_rois(a.rois); sc = np.load(os.path.join(a.out, f"{a.take}_scores.npz"))
    T, score = sc["t"], sc["score"]
    flags = list(csv.DictReader(open(os.path.join(a.out, f"{a.take}_flags.csv"))))
    t0 = get_t0(tdir, video)
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(os.path.join(a.out, f"{a.take}_annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = i / fps - t0; i += 1
        k = int(np.clip(np.searchsorted(T, t), 0, len(T) - 1))
        y_txt = H - 20
        for s, r in enumerate(rois["seats"]):
            v = float(score[s, k]); active = [f for f in flags if int(f["seat"]) == s + 1 and float(f["start_s"]) <= t <= float(f["end_s"])]
            col = (0, 0, 255) if active else ((0, 200, 255) if v > 0.3 else (0, 200, 0))
            cv2.rectangle(fr, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), col, 3 if active else 2)
            cv2.rectangle(fr, (r["x"], r["y"] + r["h"] + 6), (r["x"] + int(r["w"] * v), r["y"] + r["h"] + 16), col, -1)
            cv2.putText(fr, f"Seat {s+1} {v:.2f}", (r["x"], r["y"] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            for f in active:
                cv2.putText(fr, f"Seat {s+1}: {f['reason']}", (10, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2); y_txt -= 28
        cv2.putText(fr, f"t = {max(t,0):.1f} s", (W - 150, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        vw.write(fr)
    vw.release(); print("wrote", os.path.join(a.out, f"{a.take}_annotated.mp4"))


if __name__ == "__main__":
    main()
