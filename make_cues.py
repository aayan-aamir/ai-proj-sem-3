"""Writes data/<take>/cues.csv for YOUR 2-person script (the one you read out by hand).
Run once from the exam-monitor folder:   python make_cues.py
Take mapping:  Take1 = C1, Take2 = E-A, Take3 = E-B, Take4 = C3, Take5 = E-C
Times are the stopwatch times from your script (seconds after the clap). Put each video at data/<take>/video.mp4 first.
"""
import csv, os
from schedule import rows_for, text_for
from cue_player import FIELDS
from common import DUR

# (time_s, kind, seat, target, label)   kind: T turn, L lean, R reach, U under-desk, I innocent
EXAM = [(20, "T", 1, 2, ""), (40, "U", 2, 0, ""), (60, "I", 2, 0, "stretch"), (80, "L", 2, 1, ""),
        (100, "R", 1, 2, ""), (120, "U", 1, 0, ""), (140, "T", 2, 1, ""), (160, "I", 1, 0, "scratch"),
        (180, "L", 1, 2, ""), (200, "R", 2, 1, ""), (220, "I", 2, 0, "pen")]
EXAM_END = 240


def exam_rows():
    rows = [dict(t_cue=t, seat=s, kind=k, target=tg or "", duration=DUR[k], label=lab or k, text=text_for(k, s, tg, lab))
            for t, k, s, tg, lab in EXAM]
    rows.append(dict(t_cue=EXAM_END, seat="all", kind="end", target="", duration=0, label="end", text="Back to writing. Done."))
    return rows


for take in ["C1", "E-A", "E-B", "C3", "E-C"]:
    rows = exam_rows() if take in ("E-A", "E-C") else rows_for(take, 2)
    os.makedirs(f"data/{take}", exist_ok=True)
    with open(f"data/{take}/cues.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print("wrote", f"data/{take}/cues.csv", f"({len(rows)} rows)")
