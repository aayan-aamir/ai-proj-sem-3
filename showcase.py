"""Build a private presentation folder from aligned local recordings."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np
from common import load_gt
from vision import write_csv, audit, sample
from refine import HZ, analyse, cached_pose
from projector import export

HERE = Path(__file__).resolve().parent


def metrics(alerts, events):
    rows, counts = audit(alerts, events)
    hits = [r for r in rows if r[1] != "" and r[5] != ""]
    # Calculate the cutoff on unrounded overlap, even at the .5 boundary.
    ious = [r[7] / (max(r[2], r[6])-min(r[1], r[5])) for r in hits]
    errors = [abs(r[1]-r[5]) for r in hits]
    return rows, counts + [sum(x >= .5-1e-8 for x in ious),
                           round(float(np.mean(errors)), 2) if errors else None]


def process(folder, out, video=False, cnn=True):
    print("Processing", folder, flush=True)
    offset = float((folder/"clap.txt").read_text().strip())
    if not np.isfinite(offset) or offset < 0:
        raise ValueError("clap.txt must contain a nonnegative time in seconds")
    t, frames, duration = sample(folder/"video.mp4", offset, step=1/HZ)
    base, fine, levels, changes = analyse(t, frames, duration, offset)
    del frames
    poses = cached_pose(folder/"features.npz", t, duration) if cnn and video else None
    take = folder.name
    flags = sorted(([s+1, *flag] for s, row in enumerate(fine) for flag in row), key=lambda x:x[1])
    write_csv(out/f"{take}_flags.csv", ["seat", "start_s", "end_s", "reason"], flags)
    np.savez_compressed(out/f"{take}_signals.npz", t=t, levels=levels, transitions=changes)
    if video:
        export(folder, out, t, duration, fine, levels, poses, offset)
    # Evaluation is intentionally downstream of prediction and video rendering.
    info = dict(take=take, offset=offset, duration=duration, flags=flags,
                cnn=poses is not None, metrics=[], rows=[])
    if (folder/"gt_corrected.csv").exists() or take == "E-B":
        events = load_gt(str(folder)) if (folder/"gt_corrected.csv").exists() else []
        for method, predictions in [("Original", base), ("Refined", fine)]:
            rows, counts = metrics(predictions, events)
            info["metrics"].append([take, method, *counts])
            print(take, method, counts, flush=True)
            if method == "Refined":
                info["rows"] = rows
            write_csv(out/f"{take}_{method}_audit.csv",
                      ["seat","start","end","observed_cue","scripted_action","label_start",
                       "label_end","overlap_s","temporal_iou"], rows)
    return info


def build(root, take, out, video=True, cnn=True):
    folders = [root/take]
    if take == "E-C":
        for name in ("E-B","E-A"):
            folder = root/name
            if all((folder/file).exists() for file in ["clap.txt","video.mp4"]):
                folders.append(folder)
            else:
                print("Missing optional comparison", name)
    data = []
    for i, folder in enumerate(folders):
        data.append(process(folder, out, video and i==0, cnn))
    write_csv(out/"comparison.csv",
              ["take","method","matched","scripted","flags","unmatched","outside_label_seat_s",
               "iou_at_least_half","mean_absolute_start_error_s"],
              [row for d in data for row in d["metrics"]])
    payload = json.dumps(dict(takes=data, video=video), allow_nan=False).replace("<", "\\u003c")
    html = (HERE/"presentation.html").read_text(encoding="utf-8")
    (out/"START.html").write_text(html.replace("/*DATA*/null", payload), encoding="utf-8")
    shutil.copyfile(HERE/"WALKTHROUGH.md", out/"WALKTHROUGH.md")
    print("Open", out/"START.html", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--take", default="E-C")
    parser.add_argument("--no-cnn", action="store_true", help="Hide cached pose predictions")
    parser.add_argument("--metrics-only", action="store_true")
    options = parser.parse_args()
    root = options.root.resolve()
    for name in ("video.mp4","clap.txt"):
        path = root/options.take/name
        if not path.is_file():
            parser.error(f"Missing {path}. Run from the folder containing data, or pass --root.")
    out = Path("review_runs").resolve()/datetime.now().strftime("showcase-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print("Private output", out, flush=True)
    build(root, options.take, out, not options.metrics_only, not options.no_cnn)


if __name__ == "__main__":
    main()
