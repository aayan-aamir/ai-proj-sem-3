"""Shared helpers for the exam-monitor pipeline."""
import csv, json, os, subprocess
import numpy as np
import cv2

CLASSES = ["forward", "down", "left", "right", "lean"]   # left/right = the STUDENT'S own left/right
CROP = int(os.environ.get("CROP", 64))   # CNN input size
FPS_OBS = 5          # frames per second we sample from the video
DUR = {"T": 8, "L": 6, "R": 5, "U": 10, "I": 5}   # seconds each scripted action is held
REACT = 1.0          # seconds between the spoken cue and the action actually starting
KIND_NAME = {"T": "turn toward neighbour", "L": "lean toward neighbour",
             "R": "reach across", "U": "head down, hands under desk", "I": "innocent"}


def take_dir(root, take):
    return os.path.join(root, take)


def read_cues(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_rois(path="rois.json"):
    with open(path) as f:
        return json.load(f)


def seat_center(r):
    return r["x"] + r["w"] / 2.0


def gap_region(rois, i):
    """Box (x0,y0,x1,y1) of the desk-level gap between seat i and seat i+1 (0-based)."""
    a, b = rois["seats"][i], rois["seats"][i + 1]
    ca, cb = seat_center(a), seat_center(b)
    d = cb - ca
    desk = rois["desk_y"]
    h = max(a["h"], b["h"])
    return (int(ca + 0.3 * d), int(desk - 0.3 * h), int(cb - 0.3 * d), int(desk + 0.2 * h))


def below_region(rois, i, frame_h):
    s = rois["seats"][i]
    y0 = rois["desk_y"]
    return (s["x"], y0, s["x"] + s["w"], min(frame_h, int(y0 + 0.6 * s["h"])))


def sample_frames(video, fps_obs=FPS_OBS):
    """Yield (t_seconds, gray_frame) at ~fps_obs frames per second."""
    cap = cv2.VideoCapture(video)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(vfps / fps_obs)))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i / vfps, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), frame
        i += 1
    cap.release()


def crop_seat(gray, s):
    x, y, w, h = s["x"], s["y"], s["w"], s["h"]
    H, W = gray.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    c = gray[y0:y1, x0:x1]
    if c.size == 0:
        return np.zeros((CROP, CROP), np.uint8)
    return cv2.resize(c, (CROP, CROP), interpolation=cv2.INTER_AREA)


def detect_clap(video):
    """Find the time (s) of the first loud sound (the clap/beep) in the video's audio.
    Returns None if ffmpeg or audio is not available."""
    try:
        raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", video, "-t", "90", "-vn", "-ac", "1",
                              "-ar", "16000", "-f", "f32le", "-"], capture_output=True, timeout=120).stdout
    except Exception:
        return None
    a = np.abs(np.frombuffer(raw, dtype=np.float32))
    if a.size < 1600 or a.max() < 1e-3:
        return None
    win = 160
    n = a.size // win
    env = a[: n * win].reshape(n, win).max(axis=1)
    thr = max(0.35 * env.max(), 5 * np.median(env))
    idx = np.argmax(env > thr)
    return float(idx * win / 16000.0)


def get_t0(tdir, video):
    """Video time (s) of the clap = time 0 of the cue sheet. clap.txt overrides auto detection."""
    p = os.path.join(tdir, "clap.txt")
    if os.path.exists(p):
        return float(open(p).read().strip())
    t = detect_clap(video)
    if t is None:
        print(f"[warn] no audio clap found in {video}; assuming clap at 0.0 s. Put the time in {p} to fix.")
        return 0.0
    print(f"[info] detected clap at {t:.2f} s in {video} (override with {p})")
    return t


def gt_events(cues):
    """Scripted exam actions -> list of dicts with seat (0-based), target, kind, t0, t1, suspicious."""
    ev = []
    for c in cues:
        if c["kind"] in ("T", "L", "R", "U", "I"):
            t = float(c["t_cue"]) + REACT
            seat = int(c["seat"]) - 1
            tgt = int(c["target"]) - 1 if c.get("target") not in (None, "", "-1") else -1
            ev.append(dict(seat=seat, target=tgt, kind=c["kind"], t0=t, t1=t + DUR[c["kind"]],
                           suspicious=c["kind"] != "I"))
    return ev


def load_gt(tdir):
    """Ground-truth events for a take. Uses data/<take>/gt_corrected.csv (times fixed by watching the video) when it
    exists, otherwise the scripted cue times in cues.csv. Columns: seat,kind,target,t0,t1 (seats 1-based, times in s after the clap)."""
    p = os.path.join(tdir, "gt_corrected.csv")
    if not os.path.exists(p):
        return gt_events(read_cues(os.path.join(tdir, "cues.csv")))
    ev = []
    for r in read_cues(p):
        tg = int(r["target"]) - 1 if r["target"] not in ("", "0") else -1
        ev.append(dict(seat=int(r["seat"]) - 1, target=tg, kind=r["kind"], t0=float(r["t0"]), t1=float(r["t1"]),
                       suspicious=r["kind"] != "I"))
    return ev
