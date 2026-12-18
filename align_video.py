"""Registers a take to a reference take (fixes a camera that was bumped/moved between recordings).
Matches ORB features on the static background (bookshelves) with RANSAC, estimates a similarity transform
(shift + scale + small rotation) and warps every frame into the reference view. Needs the reference frame.

    python align_video.py --take C3 --ref C1
Moves the original to video_unaligned.mp4 and writes the aligned video as video.mp4.
"""
import argparse, os, shutil, subprocess
import numpy as np, cv2


def frame_at(video, t):
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, f = cap.read(); cap.release()
    return f


def estimate(ref_img, img):
    g1, g2 = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (ref_img, img)]
    orb = cv2.ORB_create(6000)
    k1, d1 = orb.detectAndCompute(g1, None); k2, d2 = orb.detectAndCompute(g2, None)
    m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d2, d1), key=lambda x: x.distance)[:1500]
    src = np.float32([k2[x.queryIdx].pt for x in m]); dst = np.float32([k1[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    return M, int(inl.sum()), len(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--root", default="data")
    ap.add_argument("--t", type=float, default=10.0)
    a = ap.parse_args()
    src = os.path.join(a.root, a.take, "video.mp4"); ref = os.path.join(a.root, a.ref, "video.mp4")
    M, inl, n = estimate(frame_at(ref, a.t), frame_at(src, a.t))
    s = np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2); ang = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    print(f"{a.take} -> {a.ref}: inliers {inl}/{n}, scale {s:.3f}, rotation {ang:.2f} deg, shift ({M[0,2]:.1f}, {M[1,2]:.1f}) px")
    raw = os.path.join(a.root, a.take, "video_unaligned.mp4")
    if not os.path.exists(raw):
        shutil.move(src, raw)
    cap = cv2.VideoCapture(raw); fps = cap.get(cv2.CAP_PROP_FPS); W, H = int(cap.get(3)), int(cap.get(4))
    tmp = os.path.join(a.root, a.take, "_aligned_noaudio.mp4")
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        vw.write(cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    vw.release(); cap.release()
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-i", tmp, "-i", raw, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "24",
                    "-preset", "veryfast", "-c:a", "copy", src], check=True)
    os.remove(tmp)


if __name__ == "__main__":
    main()
