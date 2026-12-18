"""Makes FAKE videos (cartoon students) so you can test the whole pipeline before you record real footage.

    python make_synthetic.py --seats 2 --root data_synth
    then run the pipeline with  --root data_synth  and  --rois data_synth/rois.json
It is only a smoke test: results on fake data mean nothing for the report.
"""
import argparse, os, json, random
import numpy as np, cv2
from schedule import rows_for
from cue_player import FIELDS
import csv
from common import DUR, REACT

W, H, FPS = 640, 360, 10
DESK = 250


def pose_for(label, seat, S):
    """(dx, dy, nose_dx, torso_shift) for a head pose; left/right = student's own (image right / image left)."""
    return {"forward": (0, 0, 0, 0), "down": (0, 34, None, 0), "left": (28, 0, 22, 0), "right": (-28, 0, -22, 0),
            "lean": (0, 8, 0, None)}[label]


def draw_student(img, cx, col, label, lean_dir=0, hand=None, rnd=None, below_jitter=False):
    dx, dy, nose, _ = pose_for(label, 0, 0)
    sh = int(lean_dir * 38)
    pts = np.array([[cx - 70 + sh, H], [cx - 55 + sh, 175], [cx + 55 + sh, 175], [cx + 70 + sh, H]], np.int32)
    cv2.fillPoly(img, [pts], col)
    hx, hy = cx + dx + sh, 125 + dy
    cv2.circle(img, (hx, hy), 32, (200, 200, 205), -1)
    if nose is not None:
        cv2.circle(img, (hx + nose, hy + 6), 7, (90, 90, 120), -1)
        cv2.circle(img, (hx + nose // 2 - 10, hy - 8), 3, (30, 30, 30), -1)
        cv2.circle(img, (hx + nose // 2 + 10, hy - 8), 3, (30, 30, 30), -1)
    # hands on the desk
    hy2 = DESK - 14
    cv2.circle(img, (cx - 30, hy2), 11, (190, 150, 130), -1)
    cv2.circle(img, (cx + 30, hy2), 11, (190, 150, 130), -1)
    if below_jitter and rnd:
        for k in (-1, 1):
            cv2.circle(img, (cx + k * (20 + rnd.randint(0, 25)), DESK + 20 + rnd.randint(0, 50)), 14, (190, 150, 130), -1)


def render_take(path, rows, n_seats, kind, seed):
    rnd = random.Random(seed)
    cxs = [int(W * (i + 0.5) / n_seats) for i in range(n_seats)]
    cols = [(60 + 40 * i, 90, 160 - 30 * i) for i in range(n_seats)]
    bright = rnd.uniform(0.85, 1.1)
    dur = float(rows[-1]["t_cue"]) + 8
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    # baseline behaviour in exams: mostly down, sometimes forward, switching every 5-12 s
    base = [[("down", 0.0)] for _ in range(n_seats)]
    for s in range(n_seats):
        t = 0.0
        while t < dur:
            t += rnd.uniform(5, 12)
            base[s].append((rnd.choice(["down", "down", "down", "forward"]), t))
    for f in range(int(dur * FPS)):
        t = f / FPS
        img = np.full((H, W, 3), 70, np.uint8)
        cv2.rectangle(img, (0, DESK), (W, H), (60, 80, 100), -1)
        for s in range(n_seats):
            label, lean, reach, jitter = None, 0, None, False
            if kind == "C":
                for r in rows:
                    if r["kind"] == "pose" and float(r["t_cue"]) <= t <= float(r["t_cue"]) + float(r["duration"]) + 0.0:
                        label = r["label"]
                        if label == "lean":
                            lean = -1 if t < 137 else 1
                label = label or "forward"
            else:
                label = [b for b in base[s] if b[1] <= t][-1][0]
                for r in rows:
                    if r["kind"] not in ("T", "L", "R", "U", "I"):
                        continue
                    t0 = float(r["t_cue"]) + REACT; t1 = t0 + DUR[r["kind"]]
                    sd, tg = int(r["seat"]) - 1, (int(r["target"]) - 1 if r["target"] != "" else -1)
                    if t0 <= t <= t1 and sd == s:
                        toward = (1 if tg > s else -1) if tg >= 0 else 0
                        if r["kind"] == "T":
                            label = "left" if toward > 0 else "right"        # toward image-right = student's LEFT
                        elif r["kind"] == "L":
                            label, lean = "lean", toward
                        elif r["kind"] == "R":
                            reach = (toward, (t - t0) / (t1 - t0))
                        elif r["kind"] == "U":
                            label, jitter = "down", True
                        else:
                            label = "forward"
            draw_student(img, cxs[s], cols[s], label, lean, rnd=rnd, below_jitter=jitter)
            if reach:
                d, p = reach
                x = int(cxs[s] + d * (np.sin(np.pi * p) * (W / n_seats) * 0.5 + 30))
                cv2.circle(img, (x, DESK - 22), 16, (190, 150, 130), -1)
            # casual small fidgets on the desk so the "no motion" baseline isn't trivial
            if rnd.random() < 0.06:
                cv2.circle(img, (cxs[s] + rnd.randint(-40, 40), DESK - 14), 12, (190, 150, 130), -1)
        img = np.clip(img.astype(np.float32) * bright + np.random.RandomState(f).randn(H, W, 3) * 4, 0, 255).astype(np.uint8)
        vw.write(img)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seats", type=int, default=2)
    ap.add_argument("--root", default="data_synth")
    a = ap.parse_args()
    os.makedirs(a.root, exist_ok=True)
    S = a.seats
    cxs = [int(W * (i + 0.5) / S) for i in range(S)]
    seats = [{"x": cx - 90, "y": 40, "w": 180, "h": 200} for cx in cxs]
    json.dump({"seats": seats, "desk_y": DESK, "frame": [W, H]}, open(os.path.join(a.root, "rois.json"), "w"))
    for i, take in enumerate(["C1", "C3", "E-A", "E-B", "E-C"]):
        rows = rows_for(take, S)
        d = os.path.join(a.root, take); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "cues.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
        open(os.path.join(d, "clap.txt"), "w").write("0.0")
        render_take(os.path.join(d, "video.mp4"), rows, S, "C" if take.startswith("C") else "E", seed=10 + i)
        print("made", take)


if __name__ == "__main__":
    main()
