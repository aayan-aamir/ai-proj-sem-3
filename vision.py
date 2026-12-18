"""Offline change detector for this fixed two-seat view. Never takes cue times as input."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np

from common import load_gt
from evidence import strict_matches
from review import HERE, run

# The 16:9 image is reduced to a small grid. Left head, left desk, shared strip,
# right head, right desk. The strip is supporting evidence, never a seat ID.
BOXES = [(37, 29, 94, 72), (25, 76, 96, 91), (87, 77, 118, 90),
         (111, 32, 173, 72), (112, 76, 180, 91)]
STEP = 2
BASE = 10
REACH = "Cross-desk change - check arm movement"
POSE = "Sustained change in head position"
DESK = "Desk change followed by stillness"


def sample(path, offset, step=STEP):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read {path}")
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        frames, times = [], []
        i, tick = 0, int(np.ceil(offset / step))
        at = tick * step
        while cap.grab():
            if i >= round(at * fps):
                ok, image = cap.retrieve()
                if not ok:
                    raise IOError(f"Decode failed at frame {i} of {path}")
                if abs(image.shape[1] / image.shape[0] - 16/9) > .025:
                    raise ValueError("Use the original landscape two-seat video")
                frames.append(cv2.resize(image, (193, 108), interpolation=cv2.INTER_AREA))
                times.append(at - offset)
                tick += 1
                at = tick * step
            i += 1
        if count > 0 and i < count - fps:
            raise IOError(f"Truncated input {path}")
        if len(times) * step < 30:
            raise ValueError("Need at least 30 seconds including a normal opening")
        return np.array(times), frames, i / fps - offset
    finally:
        cap.release()


def distances(frames):
    # Nearest normal example permits both writing and looking forward.
    out = np.zeros((len(frames), len(BOXES), 2), dtype=int)
    for k, (x, y, right, bottom) in enumerate(BOXES):
        patches = [f[y:bottom, x:right] for f in frames]
        def distance(a, b):
            return int(cv2.absdiff(a, b).mean() + .5)
        for i, p in enumerate(patches):
            out[i, k] = (distance(p, patches[max(i-1, 0)]),
                         min(distance(p, normal) for normal in patches[:BASE]))
    return out


def detect(signal):
    """Return half-open sample intervals and observable reasons. Offline look-ahead."""
    n = len(signal)
    alerts = [[], []]
    motion = signal[:, [0, 3], 0] + signal[:, [1, 4], 0]
    last = 0
    for i in range(BASE, n - 3):
        jump, gap = signal[i, 2]
        if i <= last or jump < 35 or gap < 40:
            continue
        stop = i + 1
        while stop < n:
            step, level = signal[stop, 2]
            if level < 38 or (step >= 35 and level < .82 * gap):
                break
            stop += 1
        if stop - i < 4:
            continue
        # Compare the two local changes at onset. Abstain on a tie.
        strength = motion[i-1:i+2].max(axis=0)
        if abs(strength[0] - strength[1]) < 5:
            continue
        alerts[int(strength.argmax())].append((i, stop, REACH))
        last = stop

    for seat, flags in enumerate(alerts):
        head = seat * 3
        desk = head + 1

        def busy(i):
            return any(a <= i < b for a, b, _ in flags)

        # Bridge up to three noisy samples, but never bridge a separate reach.
        groups = []
        for i in range(BASE, n):
            delta, level = signal[i, head]
            if busy(i) or level < 32 or delta > 9:
                continue
            if (not groups or i - groups[-1][1] > 3 or
                    any(busy(j) for j in range(groups[-1][1], i))):
                groups.append([i, i + 1])
            else:
                groups[-1][1] = i + 1
        flags.extend((a, b, POSE) for a, b in groups if b - a >= 5)

        # A desk interaction can continue with almost no optical flow. Require
        # a local transition, a different resting pose and repeated stillness.
        i = BASE
        while i < n - 5:
            if (signal[i, head, 0] < 10 or motion[i, seat] < 45 or busy(i)
                    or any(i < a < i+6 for a, _, _ in flags)):
                i += 1
                continue
            stable = []
            for j in range(i+1, i+6):
                dh, h = signal[j, head]
                dd, d = signal[j, desk]
                support = signal[j, 2, 1] >= 18 or d >= 50 or (dd <= 2 and d >= 38)
                if dh <= 7 and dd <= 7 and 15 <= h < 32 and d >= 32 and support:
                    stable.append(j)
            if len(stable) >= 3 and np.count_nonzero(motion[i+1:i+9, seat] <= 7) >= 3:
                start = stable[0]
                stop = i + 1
                while stop < min(n, start + 8) and not busy(stop) and motion[stop, seat] < 45:
                    stop += 1
                if stop - start >= 4:
                    flags.append((start, stop, DESK))
                    i = stop
                    continue
            i += 1
        flags.sort()
    return alerts


def audit(alerts, events):
    windows = [[(a, b) for a, b, _ in row] for row in alerts]
    pairs = strict_matches(windows, events)
    rows = []
    outside = 0.
    for s, row in enumerate(alerts):
        for j, (a, b, reason) in enumerate(row):
            event = events[pairs[s, j]] if (s, j) in pairs else None
            spans = sorted((max(a, e["t0"]), min(b, e["t1"])) for e in events
                           if e["seat"] == s and e["suspicious"] and e["t0"] < b and e["t1"] > a)
            end, covered = a, 0.
            for left, right in spans:
                covered += max(0., right - max(left, end))
                end = max(end, right)
            outside += b - a - covered
            if event:
                lo, hi = event["t0"], event["t1"]
                overlap = min(b, hi) - max(a, lo)
                iou = overlap / (max(b, hi) - min(a, lo))
                rows.append([s+1, a, b, reason, event["kind"], lo, hi, round(overlap, 2), round(iou, 3)])
            else:
                rows.append([s+1, a, b, reason, "unmatched", "", "", 0, 0])
    for k, e in enumerate(events):
        if e["suspicious"] and k not in pairs.values():
            rows.append([e["seat"]+1, "", "", "missed", e["kind"], e["t0"], e["t1"], 0, 0])
    hits = len(pairs)
    count = sum(map(len, alerts))
    total = sum(e["suspicious"] for e in events)
    return rows, [hits, total, count, count-hits, round(outside, 2)]


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def process(folder, out, clean):
    take = folder.name
    offset = float((folder / "clap.txt").read_text().strip())
    if not np.isfinite(offset) or offset < 0:
        raise ValueError(f"Invalid clap time for {take}")
    t, frames, duration = sample(folder / "video.mp4", offset)
    sig = distances(frames)
    indices = detect(sig)
    bounds = np.append(t, duration)
    alerts = [[(round(float(t[a]), 3), round(float(bounds[b]), 3), why)
               for a, b, why in row] for row in indices]
    stem = take + "_review"
    path = out / (stem + "_flags.csv")
    write_csv(path, ["seat", "start_s", "end_s", "reason"],
              sorted(([s+1, *flag] for s, row in enumerate(alerts) for flag in row), key=lambda x: x[1]))
    score = np.zeros((2, len(bounds)), dtype=np.uint8)
    for seat, row in enumerate(indices):
        for a, b, _ in row:
            score[seat, a:b] = 1
    np.savez(out / (stem + "_scores.npz"), t=bounds, score=score, distances=sig)
    # Labels are opened only after writing predictions.
    truth = folder / "gt_corrected.csv"
    labelled = truth.exists() or clean
    text = truth.read_text(encoding="utf-8-sig") if truth.exists() else "seat,kind,target,t0,t1\n"
    payload = dict(flags=path.read_text(), offset=offset, truth=text if labelled else None)
    template = (HERE / "review.html").read_text(encoding="utf-8")
    html = template.replace("/*DATA*/null", json.dumps(payload).replace("<", "\\u003c"))
    (out / (take + "_review.html")).write_text(html, encoding="utf-8")
    if labelled:
        rows, summary = audit(alerts, load_gt(str(folder)) if truth.exists() else [])
        write_csv(out / (take + "_audit.csv"),
                  ["seat", "start", "end", "observed_cue", "scripted_action", "label_start",
                   "label_end", "overlap_s", "temporal_iou"], rows)
        print(f"{take}  {summary[0]}/{summary[1]} actor events, {summary[3]} unmatched alerts,"
              f" {summary[4]} seat-seconds outside labels", flush=True)
        substantial = sum(row[-1] >= .5 for row in rows)
        print(f"{take}  {substantial} matches with at least 50% temporal IoU", flush=True)
        return [take, *summary, substantial]
    print(f"{take}  No labels. Saved predictions only.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--take", default="E-C", help="folder name under root")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    folder = args.root.resolve() / args.take
    folders = [folder]
    if args.take == "E-C" and (folder.parent / "E-B" / "video.mp4").is_file():
        folders.append(folder.parent / "E-B")
    out = Path("review_runs").resolve() / datetime.now().strftime("vision-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print("Output folder", out, flush=True)
    summaries = []
    for f in folders:
        print("Reading", f, flush=True)
        summary = process(f, out, f.name == "E-B")
        if summary:
            summaries.append(summary)
    write_csv(out / "vision_metrics.csv",
              ["take", "actor_hits", "events", "flags", "unmatched", "outside_label_seat_s", "iou_at_least_half"], summaries)
    print("Open", out / (args.take + "_review.html"), "and choose the aligned video.mp4", flush=True)
    if not args.no_video:
        run("render.py", "--review", "--root", folder.parent, "--take", args.take,
            "--rois", HERE / "rois_A_loose.json", "--out", out)


if __name__ == "__main__":
    main()
