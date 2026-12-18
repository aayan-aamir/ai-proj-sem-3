"""Draw the seat boxes once. Run on the first frame of any take (the phone must not move afterwards).

    python pick_rois.py data/C1/video.mp4 --seats 2

For each seat: drag a box around that student's HEAD + SHOULDERS (upper body), press ENTER/SPACE.
Then click once on the DESK EDGE line (where the table top is), press any key.
Saves rois.json. After seat swaps keep the same boxes (the boxes are positions, not people).
"""
import argparse, json, cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--seats", type=int, required=True)
    ap.add_argument("--out", default="rois.json")
    ap.add_argument("--at", type=float, default=3.0, help="seconds into the video to grab the frame")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, a.at * 1000)
    ok, frame = cap.read()
    assert ok, "could not read a frame"
    H, W = frame.shape[:2]
    scale = min(1.0, 1280 / W)
    disp = cv2.resize(frame, None, fx=scale, fy=scale)
    seats = []
    for i in range(a.seats):
        r = cv2.selectROI(f"Seat {i+1} (left to right): drag head+shoulders, ENTER", disp, False)
        seats.append({"x": int(r[0] / scale), "y": int(r[1] / scale), "w": int(r[2] / scale), "h": int(r[3] / scale)})
        cv2.destroyAllWindows()
    click = {}

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            click["y"] = y

    cv2.namedWindow("click the DESK EDGE, then press any key")
    cv2.setMouseCallback("click the DESK EDGE, then press any key", cb)
    cv2.imshow("click the DESK EDGE, then press any key", disp)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    desk = int(click.get("y", disp.shape[0] * 0.7) / scale)
    json.dump({"seats": seats, "desk_y": desk, "frame": [W, H]}, open(a.out, "w"), indent=1)
    print("saved", a.out, seats, "desk_y", desk)


if __name__ == "__main__":
    main()
