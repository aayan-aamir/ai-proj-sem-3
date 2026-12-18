"""Per-frame features for an exam take: CNN orientation probabilities + classical motion features.

    python extract_features.py --take E-A
Writes data/<take>/features.npz
Motion (no learning): Farneback dense optical flow in the desk-level gap between neighbouring seats,
and frame differencing below the desk line.
"""
import argparse, os
import numpy as np, cv2, torch
from common import *
from cnn import OrientNet, to_tensor


def flow_mag(prev, cur, box):
    x0, y0, x1, y1 = box
    p, c = prev[y0:y1, x0:x1], cur[y0:y1, x0:x1]
    if p.size == 0 or min(p.shape) < 8:
        return 0.0
    sc = 96.0 / p.shape[1]
    p, c = cv2.resize(p, None, fx=sc, fy=sc), cv2.resize(c, None, fx=sc, fy=sc)
    f = cv2.calcOpticalFlowFarneback(p, c, None, 0.5, 2, 15, 2, 5, 1.2, 0)
    m = np.linalg.norm(f, axis=2)
    return float(np.percentile(m, 90))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--rois", default="rois.json")
    ap.add_argument("--model", default="model.pt")
    ap.add_argument("--output", help="write features to this NPZ instead of the data directory")
    a = ap.parse_args()
    tdir = take_dir(a.root, a.take)
    video = os.path.join(tdir, "video.mp4")
    rois = load_rois(a.rois); S = len(rois["seats"]); H = rois["frame"][1]
    net = OrientNet(); net.load_state_dict(torch.load(a.model, map_location="cpu", weights_only=True)); net.eval()
    t0 = get_t0(tdir, video)
    T, P, MG, MB = [], [], [], []
    prev = None
    for t, gray, _ in sample_frames(video):
        if (gray.shape[1], gray.shape[0]) != tuple(rois["frame"]):
            w, h = rois["frame"]
            if abs(gray.shape[1] / gray.shape[0] - w / h) > 0.02:
                raise ValueError(f"{video}: expected an upright video matching the ROI aspect ratio")
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        if t < t0 - 1:
            prev = gray; continue
        crops = np.stack([crop_seat(gray, s) for s in rois["seats"]])
        with torch.no_grad():
            probs = torch.softmax(net(to_tensor(crops)), 1).numpy()
        mg, mb = np.zeros(S), np.zeros(S)
        if prev is not None:
            gaps = [flow_mag(prev, gray, gap_region(rois, i)) for i in range(S - 1)]
            for i in range(S):
                nb = [gaps[j] for j in (i - 1, i) if 0 <= j < S - 1]
                mg[i] = max(nb) if nb else 0.0
                x0, y0, x1, y1 = below_region(rois, i, H)
                d = cv2.absdiff(prev[y0:y1, x0:x1], gray[y0:y1, x0:x1])
                mb[i] = float(d.mean() / 255.0) if d.size else 0.0
        T.append(t - t0); P.append(probs); MG.append(mg); MB.append(mb); prev = gray
    if len(T) < 2:
        raise ValueError(f"No usable frames in {video}. Check the video, codec and clap time.")
    dest = a.output or os.path.join(tdir, "features.npz")
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    np.savez_compressed(dest, t=np.array(T), probs=np.array(P), mgap=np.array(MG), mbelow=np.array(MB))
    print(a.take, "frames:", len(T), "seats:", S)


if __name__ == "__main__":
    main()
