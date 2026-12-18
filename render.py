"""Offline review video. Times on screen are relative to the clap."""
import argparse
import csv
from pathlib import Path
import re

import cv2
import numpy as np
from common import get_t0, load_rois


def label(flag, t):
    reason = re.sub(r" for [\d.]+ s$", "", flag["reason"])
    return f"{reason}  /  {max(0, t - float(flag['start_s'])):.1f}s"


def put(image, text, x, y, width, size, col):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(size, width / max(1, cv2.getTextSize(text, font, 1, 1)[0][0]))
    cv2.putText(image, text, (x, y), font, scale, col, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--rois", default="rois.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--review", action="store_true", help="use the corroborated Review intervals")
    ap.add_argument("--pose-only", action="store_true", help="render the no-motion ablation")
    a = ap.parse_args()
    tdir = Path(a.root) / a.take
    video = str(tdir / "video.mp4")
    rois = load_rois(a.rois)
    seats = rois["seats"]
    stem = a.take + ("_review" if a.review else "")
    if a.pose_only:
        stem += "_pose"
    with (Path(a.out) / f"{stem}_flags.csv").open(newline="") as fh:
        flags = list(csv.DictReader(fh))
    with np.load(Path(a.out) / f"{stem}_scores.npz") as scores:
        times = scores["t"]
        if scores["score"].shape != (len(seats), len(times)):
            raise ValueError("Seat count or timebase differs from the score file")
    t0 = get_t0(str(tdir), video)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Cannot decode {video}")
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if count > 0 and abs(count / fps - t0 - times[-1]) > 1:
        raise ValueError("Video duration and feature times differ. Check the take and clap.txt.")
    w, h = rois["frame"]
    width = 1280
    height = 2 * round(width * h / w / 2)
    dest = Path(a.out) / f"{stem}_annotated.mp4"
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height+132))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("MP4 encoder unavailable. Try the HTML player.")
    navy, white, amber, teal = (39, 27, 17), (250, 249, 246), (92, 191, 255), (202, 211, 106)
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if abs(frame.shape[1] / frame.shape[0] - w / h) > .02:
                raise ValueError("Camera aspect ratio differs from seat calibration")
            t = i / fps - t0
            i += 1
            view = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            out = cv2.copyMakeBorder(view, 46, 86, 0, 0, cv2.BORDER_CONSTANT, value=navy)
            put(out, f"CS-272   /   {stem}     OFFLINE REVIEW", 24, 30, 500, .65, white)
            put(out, "Staged session    /    Human review required", 552, 30, 500, .6, teal)
            put(out, f"{t:7.1f} s", 1110, 30, 150, .69, white)
            for s, roi in enumerate(seats, 1):
                flag = next((f for f in flags if int(f["seat"]) == s and
                             float(f["start_s"]) <= t <= float(f["end_s"])), None)
                col = amber if flag else teal
                x = (s-1) * width // len(seats) + 24
                space = width // len(seats) - 50
                status = "REVIEW" if flag else "No active alert"
                put(out, f"SEAT {s}     {status}", x, height+78, space, .65, col)
                if flag:
                    put(out, label(flag, t), x, height+111, space, .72, white)
                    x1 = round(roi["x"] * width / w)
                    x2 = round((roi["x"] + roi["w"]) * width / w)
                    cv2.line(out, (x1, height+44), (x2, height+44), amber, 5)
            writer.write(out)
    finally:
        cap.release()
        writer.release()
    if not i or (count > 0 and i < count - fps) or not dest.stat().st_size:
        raise IOError(f"Incomplete video output after {i} frames")
    print("Wrote silent review copy:", dest)
    import subprocess
    from playback import convert
    try:
        convert(dest)
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print("H.264 conversion failed:", exc)
        print("Open review.html with the original video, or retry with python playback.py", dest)


if __name__ == "__main__":
    main()
