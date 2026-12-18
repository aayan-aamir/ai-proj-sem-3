"""Fine timing for offline review. Prediction functions have no access to annotations."""
import numpy as np
import cv2

from vision import BOXES, STEP, detect, distances, DESK, REACH, POSE
from projector import HEAD

HZ = 5


def movement(frames):
    # Compare the two sides of a transition. Separately compute a trailing
    # readout so the blue indicator does not flash before movement starts.
    x = np.zeros((len(frames), 5), float)
    level = np.zeros((len(frames), 2), float)
    for j, (left, top, right, bottom) in enumerate(BOXES):
        patches = [f[top:bottom, left:right] for f in frames]
        for i, p in enumerate(patches):
            x[i, j] = cv2.absdiff(patches[max(0, i-2)], patches[min(len(frames)-1, i+2)]).mean()
            if j in (0, 3):
                s = j//3
                delta = cv2.absdiff(patches[max(0, i-2)], p).mean()
                level[i, s] = max(np.clip((delta-1.5)/15., 0., 1.), .64*level[max(0, i-1), s])
    return x, level


def refine(coarse, t, changes, duration):
    """Locate transition peaks near existing candidates. Do not invent new alerts."""
    result = [[], []]

    def peak(column, lo, hi, floor, fallback):
        mask = np.flatnonzero((t >= lo-1e-6) & (t <= hi+1e-6))
        if len(mask):
            k = mask[np.argmax(changes[mask, column])]
            if changes[k, column] >= floor:
                return float(t[k])
        return fallback

    for s, row in enumerate(coarse):
        head, desk = s*3, s*3+1
        for i, (a, b, why) in enumerate(row):
            prev = result[s][-1][1] if result[s] else 0.
            following = row[i+1][0] if i+1 < len(row) else duration
            start, stop = a, b
            if why == REACH:
                start = peak(2, a-2.4, a+2.4, 28, a)
                stop = peak(2, b-2.4, b+2.4, 28, b)
            elif why == POSE:
                start = peak(head, a-4, a+4, 12, a)
                stop = peak(head, b-2.4, b+2.4, 12, b)
            else:
                # After a lean, the desk changing may just be the return
                # to the seat. Look for an independent head shift afterwards.
                after_pose = i > 0 and row[i-1][2] == POSE and a-prev <= 8
                isolated = ((t >= a-1) & (t <= min(a+7, b-2)) &
                            (changes[:, head] >= 8) &
                            (changes[:, head] > 1.7*changes[:, desk]))
                consistent = np.convolve(isolated.astype(int), [1,1,1], mode="same") >= 2
                candidates = np.flatnonzero(isolated & consistent)
                if after_pose and len(candidates):
                    k = candidates[np.argmax(changes[candidates, head])]
                    start = float(t[k])
                    stop = min(start + (b-a), following, duration)
                    why = HEAD
                else:
                    transition = peak(desk, max(prev, a-7), a+.6, 20, a)
                    start = peak(head, transition, min(transition+1.2, a), 9, transition)
                    stop = peak(desk, b-3, b+3, 18, b)
            start, stop = max(prev, start), min(following, duration, stop)
            if stop-start < 2:
                start, stop, why = a, b, row[i][2]
            result[s].append((round(start, 3), round(stop, 3), why))
    return result


def analyse(t, frames, duration, offset):
    ticks = np.rint((t+offset)*HZ).astype(int)
    idx = np.flatnonzero(ticks % (STEP*HZ) == 0)
    if len(idx) < 15:
        raise ValueError("Include at least 32 seconds of footage with an ordinary opening.")
    coarse = detect(distances([frames[i] for i in idx]))
    edges = np.append(t[idx], duration)
    base = [[(round(float(edges[a]), 3), round(float(edges[b]), 3), why)
             for a,b,why in row] for row in coarse]
    changes, level = movement(frames)
    return base, refine(base, t, changes, duration), level, changes


def cached_pose(path, t, duration):
    """Smoothed, optional CNN display. Never substitute missing or stale predictions."""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as f:
            times, probs = f["t"], f["probs"]
        if (times.ndim != 1 or len(times) < 3 or probs.shape != (len(times), 2, 5)
                or not np.isfinite(times).all() or not np.isfinite(probs).all()
                or times[0] > .6 or abs(times[-1]-duration) > .75
                or np.any(np.diff(times) <= 0) or np.any(np.diff(times) > .6)
                or np.min(probs) < 0 or not np.allclose(probs.sum(axis=2), 1, atol=.01)):
            raise ValueError("unexpected probability shape, values or recording length")
    except (ValueError, OSError, KeyError, EOFError) as exc:
        print("Skipping CNN overlay:", exc)
        return None
    poses = []
    for now in t:
        a,b = np.searchsorted(times, [now-.55, now+.001])
        pair = []
        for s in range(2):
            names = ["FORWARD", "DOWN", "INWARD" if s==0 else "OUTWARD",
                     "OUTWARD" if s==0 else "INWARD", "LEAN"]
            p = probs[a:b, s].mean(axis=0) if b>a else np.zeros(5)
            pair.append(names[p.argmax()] if p.max() >= .65 else "UNCERTAIN")
        poses.append(pair)
    return poses
