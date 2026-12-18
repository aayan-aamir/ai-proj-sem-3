"""Offline evidence checks for the staged two-seat experiment. No test labels enter inference."""
import numpy as np


def smooth(values, t, seconds=1.4):
    """Centred mean on the recorded timebase. The edges use available samples only."""
    t = np.asarray(t, dtype=float)
    left = np.searchsorted(t, t - seconds / 2)
    right = np.searchsorted(t, t + seconds / 2, side="right")
    total = np.r_[0., np.cumsum(values, dtype=float)]
    return (total[right] - total[left]) / (right - left)


def motion_floor(X, states):
    """Use each seat's own typical non-event movement during calibration."""
    normal = X[states < 2, 6]
    if not len(normal):
        raise ValueError("Calibration needs some ordinary activity per seat")
    return max(0.01, float(np.quantile(normal, .90)))


def cues(X, t, floor, motion):
    # A lean label has no left/right information. Gap flow belongs to the pair.
    toward = smooth(X[:, 2], t)
    lean = smooth(X[:, 4], t)
    down = smooth(X[:, 1], t)
    moving = smooth(X[:, 6] > floor, t) if motion else np.zeros(len(t))
    return {"turn toward adjacent seat": toward,
            "lean-like pose": lean,
            "head down + desk-area motion": np.minimum(down, moving)}


def guarded_score(posterior, X, t, floor, motion=True):
    # Require sustained local evidence AND a high HMM posterior. A single spike or
    # identical gap signal at both seats cannot produce a seat-specific flag alone.
    evidence = np.maximum.reduce(list(cues(X, t, floor, motion).values()))
    return np.minimum(smooth(posterior, t), evidence)


def describe(X, t, start, end, floor, motion=True):
    mask = (t >= start) & (t <= end)
    values = cues(X, t, floor, motion)
    strengths = {name: float(x[mask].mean()) for name, x in values.items()}
    key = max(strengths, key=strengths.get)
    return key if strengths[key] >= .5 else "mixed posture cues"


def strict_matches(flags, events):
    """One alert per event, original actor only, >=1 second overlap, no padding.
    Maximum cardinality matching avoids assigning one long alert to many events.
    """
    assigned = {}

    def match(i, seen):
        e = events[i]
        s = e["seat"]
        for j, (a, b) in enumerate(flags[s]):
            key = (s, j)
            if key in seen or min(b, e["t1"]) - max(a, e["t0"]) < 1.0 - 1e-6:
                continue
            seen.add(key)
            if key not in assigned or match(assigned[key], seen):
                assigned[key] = i
                return True
        return False

    for i, e in enumerate(events):
        if e["suspicious"]:
            match(i, set())
    return assigned
