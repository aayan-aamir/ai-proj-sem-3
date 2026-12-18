"""Projector export. This module receives predictions only, never labels."""
import csv
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg as ff
import numpy as np

from vision import BOXES, REACH, POSE, DESK

# OpenCV uses BGR.
INK, PANEL, LINE = (32, 22, 12), (49, 36, 21), (84, 69, 52)
WHITE, SOFT = (248, 248, 245), (208, 193, 170)
TEAL, GOLD, ICE = (182, 219, 86), (77, 188, 255), (255, 202, 96)
W, H = 1280, 960
HEAD = "Head shift with little desk motion"
NAMES = {REACH: "Movement across desks", POSE: "Sustained head shift",
         DESK: "Desk movement, then stillness", HEAD: "Head shift at a still desk"}


def clock(t):
    n = round(abs(t)*10)
    return ("-" if t < 0 else "") + f"{n//600:02d}:{n//10%60:02d}.{n%10}"


def title(img, words, x, y, size=.65, color=WHITE, bold=1, maxw=600):
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(words, font, size, bold)[0][0]
    cv2.putText(img, words, (x, y), font, size*min(1, maxw/max(width, 1)),
                color, bold, cv2.LINE_AA)


def bracket(img, box, color, thickness=3):
    x, y, r, b = box
    for xx, dx in ((x, 1), (r, -1)):
        for yy, dy in ((y, 1), (b, -1)):
            cv2.polylines(img, [np.array([[xx+dx*27, yy], [xx, yy], [xx, yy+dy*22]], np.int32)],
                          False, color, thickness, cv2.LINE_AA)


def chapters(alerts, duration):
    # Include quiet context plus every alert onset, in chronological order.
    # Never select by success against scripted times.
    starts = sorted(a for row in alerts for a, _, _ in row)
    intervals = [(0., min(6., duration))]
    intervals += [(max(0., a-2.5), min(duration, a+6.5)) for a in starts]
    gaps, end = [], 20.
    for a, b, _ in sorted(f for row in alerts for f in row):
        if a - end >= 8:
            gaps.append((end, a))
        end = max(end, b)
    if duration - end >= 8:
        gaps.append((end, duration))
    if gaps:
        a, b = max(gaps, key=lambda g: g[1]-g[0])
        mid = (a+b)/2
        intervals.append((mid-3, mid+3))
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]+1:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def draw(frame, now, duration, alerts, levels, poses, take):
    img = np.empty((H, W, 3), np.uint8)
    img[:] = INK
    img[56:776] = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    img[17:40, 25:31] = TEAL
    title(img, "EXAM REVIEW", 45, 37, .79, WHITE, 2)
    title(img, f"{take}    /    TWO SEATS", 274, 36, .62, SOFT)
    title(img, "OFFLINE     /     HUMAN REVIEW", 663, 36, .59, SOFT)
    title(img, clock(now), 1092, 38, .88, WHITE, 2, 160)
    for s, row in enumerate(alerts):
        x = 16 + 632*s
        flag = next((f for f in row if f[0] <= now < f[1]), None)
        col = GOLD if flag else TEAL
        img[789:920, x:x+616] = PANEL
        img[789:920, x:x+5] = col
        title(img, f"SEAT 0{s+1}", x+20, 819, .61, WHITE, 2)
        status = "REVIEW" if flag else ("CALIBRATING" if now < 20 else "NO ALERT")
        title(img, status, x+159, 819, .64, col, 2)
        if flag:
            start, _, why = flag
            title(img, f"{now-start:.1f} s", x+492, 819, .65, col, 2, 110)
            words = NAMES[why]
        else:
            words = "Learning the usual view" if now < 20 else "No sustained alert"
        title(img, words, x+20, 861, .88, WHITE, 2, 576)
        title(img, "HEAD MOTION", x+20, 899, .52, SOFT)
        for j in range(10):
            u = x+158+13*j
            img[886:899, u:u+9] = ICE if j+.5 < levels[s]*10 else LINE
        if poses:
            title(img, "CNN   "+poses[s], x+319, 899, .54, SOFT, 1, 277)
        elif levels[s] >= .42:
            title(img, "MOVEMENT", x+319, 899, .54, ICE)
        if flag or levels[s] >= .42:
            # Fixed evidence windows, not bounding boxes or a tracking claim.
            k = 3*s
            if flag and why == REACH:
                box = (340, 539, 900, 705)
            elif flag and why == DESK:
                box = (145+587*s, 536, 632+587*s, 707)
            else:
                a, b, c, d = BOXES[k]
                box = (round(a*W/193), 56+round(b*720/108), round(c*W/193), 56+round(d*720/108))
            bracket(img, box, col if flag else ICE, 4 if flag else 2)
        y = 932 + s*10
        img[y:y+5, 18:1262] = LINE
        for a, b, _ in row:
            img[y:y+5, 18+int(1244*a/duration):18+int(1244*b/duration)] = GOLD
    cursor = 18+round(1244*np.clip(now/duration, 0, 1))
    img[928:951, cursor-1:cursor+2] = WHITE
    return img


def export(folder, out, t, duration, alerts, levels, poses, offset):
    cap = cv2.VideoCapture(str(folder / "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise IOError("Cannot read video for export")
    cuts = chapters(alerts, duration)
    paths = [out/"full_review.mp4", out/"demo.mp4"]
    with (out/"clips.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "source_start_after_clap_s", "source_end_after_clap_s"])
        for j, (a, b) in enumerate(cuts):
            w.writerow([j+1, round(a, 3), round(b, 3)])
    writers = []
    i = 0
    try:
        for path in paths:
            w = ff.write_frames(str(path), (W, H), pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
                                fps=fps, codec="libx264", quality=None, ffmpeg_log_level="error",
                                output_params=["-preset", "veryfast", "-crf", "19", "-movflags", "+faststart"])
            w.send(None)
            writers.append(w)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = i/fps-offset
            k = max(0, int(np.searchsorted(t, now+1e-6, side="right"))-1)
            image = draw(frame, now, duration, alerts, levels[k], poses[k] if poses else None, folder.name)
            writers[0].send(image)
            for j, (a, b) in enumerate(cuts):
                if a <= now < b:
                    image[0:56, 615:1060] = INK
                    title(image, f"EXCERPT   {j+1:02d} / {len(cuts):02d}     SOURCE TIME", 640, 36, .59, TEAL, 2, 410)
                    writers[1].send(image)
                    break
            if i % max(1, round(30*fps)) == 0:
                print(f"Rendering  {100*i/fps/(duration+offset):.0f}%", flush=True)
            i += 1
    finally:
        cap.release()
        for w in writers:
            w.close()
    if abs(i/fps - duration - offset) > .5:
        raise IOError("Incomplete source decode")
    for path, expected in zip(paths, [i/fps, sum(b-a for a,b in cuts)]):
        probe = cv2.VideoCapture(str(path))
        length = probe.get(cv2.CAP_PROP_FRAME_COUNT)/fps
        probe.release()
        if length <= 0 or abs(length-expected) > max(1., len(cuts)/fps):
            raise IOError(f"Incomplete output {path}")
        subprocess.run([ff.get_ffmpeg_exe(), "-v", "error", "-xerror", "-i", str(path),
                        "-map", "0:v:0", "-f", "null", "-"], check=True)
        print("Verified", path, flush=True)
