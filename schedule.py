"""Builds the cue schedule (what to say, when) for each kind of take."""
import random
from common import DUR

POSES = [("forward", 5, 25, "Everyone, look FORWARD."), ("down", 35, 25, "Everyone, look DOWN and write."),
         ("left", 65, 25, "Everyone, turn to YOUR LEFT."), ("right", 95, 25, "Everyone, turn to YOUR RIGHT."),
         ("lean", 125, 12, "Everyone, LEAN to your left."), ("lean", 137, 13, "Now LEAN to your right.")]
POSE_END = 150
INNOCENT = [("stretch", "stretch."), ("clock", "glance at the clock."), ("scratch", "scratch your head."),
            ("ceiling", "look at the ceiling."), ("pen", "drop your pen."), ("chin", "rest your chin on your hand.")]

# The exact 4-seat table that is printed in the director PDF (time_s, kind, seat, target / label)
TABLE4 = [(20, "T", 1, 2), (40, "U", 3, 0), (60, "I", 2, "stretch"), (80, "L", 4, 3), (100, "R", 2, 3), (120, "U", 1, 0),
          (140, "T", 3, 4), (160, "I", 4, "clock"), (180, "L", 2, 1), (200, "R", 3, 4), (220, "I", 1, "scratch"),
          (240, "U", 4, 0), (260, "T", 2, 1), (280, "L", 1, 2), (300, "I", 3, "ceiling"), (320, "R", 4, 3),
          (340, "U", 2, 0), (360, "L", 3, 2), (380, "R", 1, 2), (400, "T", 4, 3), (420, "I", 2, "pen"),
          (440, "I", 3, "chin")]


def text_for(kind, seat, target, label=""):
    if kind == "T": return f"Seat {seat}, turn and look at Seat {target}."
    if kind == "L": return f"Seat {seat}, lean toward Seat {target}."
    if kind == "R": return f"Seat {seat}, reach across to Seat {target}."
    if kind == "U": return f"Seat {seat}, head down, hands under the desk."
    return f"Seat {seat}, " + dict(INNOCENT)[label]


def exam_schedule(n_seats, seed=1):
    """Returns list of (t_cue, kind, seat(1-based), target(1-based or 0), label)."""
    if n_seats == 4:
        return [(t, k, s, (x if k != "I" else 0), (x if k == "I" else "")) for t, k, s, x in TABLE4]
    rnd = random.Random(seed)
    reps = 2 if n_seats <= 2 else 1
    items = []
    for s in range(1, n_seats + 1):
        for _ in range(reps):
            for k in "TLRU":
                nb = [x for x in (s - 1, s + 1) if 1 <= x <= n_seats]
                items.append((k, s, rnd.choice(nb) if k != "U" else 0, ""))
    n_inn = 6
    for j in range(n_inn):
        items.append(("I", j % n_seats + 1, 0, INNOCENT[j % len(INNOCENT)][0]))
    best = None
    for max_run in (1, 2):
        for _ in range(4000):
            rnd.shuffle(items)
            run, ok = 1, True
            for a, b in zip(items, items[1:]):
                run = run + 1 if a[1] == b[1] else 1
                if run > max_run:
                    ok = False
                    break
            if ok:
                best = list(items)
                break
        if best:
            break
    items = best or items
    return [(20 * (i + 1), k, s, t, lab) for i, (k, s, t, lab) in enumerate(items)]


def rows_for(take, n_seats, seed=1):
    """Cue rows (dict) for a take. take starting with C = poses, E-B = clean, other E* = scripted exam."""
    rows = []
    if take.upper().startswith("C"):
        for label, t, d, txt in POSES:
            rows.append(dict(t_cue=t, seat="all", kind="pose", target="", duration=d, label=label, text=txt))
        end = POSE_END
    elif take.upper() == "E-B":
        rows.append(dict(t_cue=5, seat="all", kind="clean", target="", duration=240, label="clean",
                         text="Normal exam. Write like it is a real exam. No tricks, no cheating."))
        end = 245
    else:
        for t, k, s, tgt, lab in exam_schedule(n_seats, seed):
            rows.append(dict(t_cue=t, seat=s, kind=k, target=tgt if tgt else "", duration=DUR[k],
                             label=lab or k, text=text_for(k, s, tgt, lab)))
        end = rows[-1]["t_cue"] + 20
    rows.append(dict(t_cue=end, seat="all", kind="end", target="", duration=0, label="end", text="Done. Back to writing."))
    return rows


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    for r in rows_for("E-A", n):
        print(f"{int(r['t_cue'])//60}:{int(r['t_cue'])%60:02d}  {r['text']}")
