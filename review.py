"""Run from an existing project directory using its local data/ and Python environment."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TAKES = ("E-A", "E-B", "E-C")


def run(script, *args):
    print("\nRunning", script, *args, flush=True)
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--rois", type=Path, default=HERE / "rois_A_loose.json")
    ap.add_argument("--no-video", action="store_true", help="evaluate without encoding an MP4")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--rebuild", action="store_true", help="train from calibration crops and re-extract features")
    group.add_argument("--model", type=Path, help="re-extract with an existing trusted CNN state dict")
    a = ap.parse_args()
    root = a.root.resolve()
    required = [root / k / "gt_corrected.csv" for k in ("E-A", "E-C")]
    if a.rebuild:
        required.extend(root / k / "crops.npz" for k in ("C1", "C3"))
    if a.model:
        required.append(a.model)
    rebuild_features = a.rebuild or a.model is not None
    for take in TAKES:
        if not rebuild_features:
            required.append(root / take / "features.npz")
        if rebuild_features or (take == "E-C" and not a.no_video):
            required.extend([root / take / "video.mp4", root / take / "clap.txt"])
    if rebuild_features or not a.no_video:
        required.append(a.rois)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        ap.error("Missing inputs (use --root to point at data, or --no-video for metrics only):\n" + "\n".join(missing))

    out = Path("review_runs").resolve() / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print("Output folder", out, flush=True)
    model = a.model
    if a.rebuild:
        for tr, te in (("C1", "C3"), ("C3", "C1")):
            run("train_cnn.py", "--root", root, "--train", tr, "--test", te,
                "--out", out / f"cross_{tr}_to_{te}")
        model = out / "combined" / "model.pt"
        extra = ["--extra", "E-A"] if (root / "E-A" / "weak.npz").exists() else []
        run("train_cnn.py", "--root", root, "--train", "C1", "C3", *extra,
            "--out", model.parent, "--model-out", model)
    inputs = root
    if rebuild_features:
        inputs = out / "features"
        for take in TAKES:
            folder = inputs / take
            folder.mkdir(parents=True)
            if take != "E-B":
                shutil.copyfile(root / take / "gt_corrected.csv", folder / "gt_corrected.csv")
            run("extract_features.py", "--take", take, "--root", root, "--rois", a.rois,
                "--model", model, "--output", folder / "features.npz")
    run("evaluate.py", "--root", inputs, "--out", out)
    from report import build
    source = ("CNN retrained from calibration crops" if a.rebuild else
              "User-supplied CNN checkpoint" if a.model else "Cached CNN and motion features")
    build(out, source)
    clap = root / "E-C" / "clap.txt"
    payload = dict(flags=(out / "E-C_review_flags.csv").read_text(),
                   alternatives={name: (out / (name + "_flags.csv")).read_text()
                                 for name in ("E-C", "E-C_pose", "E-C_review", "E-C_review_pose")},
                   truth=(root / "E-C" / "gt_corrected.csv").read_text(encoding="utf-8-sig"),
                   offset=float(clap.read_text()) if clap.exists() else 0)
    html = (HERE / "review.html").read_text(encoding="utf-8")
    (out / "review.html").write_text(html.replace("/*DATA*/null", json.dumps(payload).replace("<", "\\u003c")),
                                     encoding="utf-8")
    if not a.no_video:
        run("render.py", "--review", "--root", root, "--take", "E-C", "--rois", a.rois, "--out", out)
    print("\nOpen", out / "report.html", "and", out / "review.html")


if __name__ == "__main__":
    main()
