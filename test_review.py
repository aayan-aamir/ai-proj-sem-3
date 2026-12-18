"""Run with python -m unittest -v. All recordings here are synthetic."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
from evidence import guarded_score, strict_matches, smooth
from hmm import seat_features
from render import label


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(50) / 5
        self.X = np.zeros((50, 7))
        self.high = np.ones(50)

    def test_shared_flow_cannot_accuse_either_seat(self):
        self.X[:, 5] = 100
        self.X[:, 0] = 1
        self.assertFalse(guarded_score(self.high, self.X, self.t, .3).any())

    def test_desk_requires_both_signals(self):
        self.X[:, 1] = 1
        self.assertFalse(guarded_score(self.high, self.X, self.t, .3).any())
        self.X[:, 6] = .5
        self.assertTrue(guarded_score(self.high, self.X, self.t, .3).all())
        self.assertFalse(guarded_score(self.high, self.X, self.t, .3, False).any())

    def test_one_bad_frame(self):
        self.X[20, 4] = 1
        self.assertLess(guarded_score(self.high, self.X, self.t, .3).max(), .5)
        np.testing.assert_allclose(smooth(self.high, self.t), 1.)

    def test_neighbour_direction(self):
        f = dict(probs=np.zeros((50, 2, 5)), mgap=np.zeros((50, 2)), mbelow=np.zeros((50, 2)))
        f["probs"][:, :, 2] = 1
        self.assertTrue(seat_features(f, 0)[:, 2].all())
        self.assertFalse(seat_features(f, 1)[:, 2].any())

    def test_one_to_one_actor_matching(self):
        events = [dict(suspicious=True, seat=0, target=1, kind="R", t0=i, t1=i+4) for i in (4, 12)]
        self.assertEqual(len(strict_matches([[(2, 16)], [(4, 8)]], events)), 1)
        self.assertEqual(len(strict_matches([[(2, 16), (4, 7)], []], events)), 2)
        self.assertEqual(len(strict_matches([[(3, 4.1)], []], events)), 0)

    def test_elapsed_time(self):
        f = dict(reason="lean for 59 s", start_s="70.5")
        self.assertEqual(label(f, 89.5), "lean  /  19.0s")

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            t = np.arange(100) / 5
            for take in ("E-A", "E-B", "E-C"):
                d = root / take
                d.mkdir(parents=True)
                p = np.zeros((100, 2, 5))
                p[:, :, 0] = 1
                if take != "E-B":
                    p[20:65, 0] = [0, 0, 1, 0, 0]
                    (d / "gt_corrected.csv").write_text("seat,kind,target,t0,t1\n1,T,2,4,12.8\n")
                np.savez(d / "features.npz", t=t, probs=p, mgap=np.zeros((100, 2)), mbelow=np.zeros((100, 2)))
            d = root / "E-C"
            (d / "clap.txt").write_text("0")
            writer = cv2.VideoWriter(str(d / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 180))
            self.assertTrue(writer.isOpened())
            for _ in t:
                writer.write(np.zeros((180, 320, 3), np.uint8))
            writer.release()
            script = Path(__file__).resolve().with_name("review.py")
            subprocess.run([sys.executable, str(script)], check=True, cwd=tmp)
            out, = (Path(tmp) / "review_runs").iterdir()
            with (out / "metrics.csv").open() as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 18)
            review = {r["take"]:r for r in rows if r["method"] == "Review" and r["motion"] == "with motion"}
            self.assertEqual(review["E-C"]["actor_hits"], "1")
            self.assertEqual(review["E-B"]["flags"], "0")
            self.assertTrue((out / "E-C_review_annotated.mp4").stat().st_size > 0)
            self.assertTrue((out / "review.html").exists())
            report = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn("data:image/png;base64,", report)
            self.assertIn("Cached CNN and motion features", report)
            self.assertTrue((out / "E-C_review_pose_ranked.csv").exists())

    def test_cnn_checkpoints_and_extraction(self):
        import importlib.util
        if not all(importlib.util.find_spec(name) for name in ("torch", "sklearn")):
            self.skipTest("Full CNN dependencies not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            here = Path(__file__).resolve().parent
            rng = np.random.default_rng(42)
            for take in ("C1", "C3"):
                d = root / take
                d.mkdir()
                np.savez(d / "crops.npz", X=rng.integers(0, 256, (100, 64, 64), dtype=np.uint8),
                         seat=np.zeros(100, int), y=np.repeat(np.arange(5), 20), t=np.arange(100)/5)
            sentinel = root / "model.pt"
            sentinel.write_bytes(b"original")
            subprocess.run([sys.executable, str(here / "train_cnn.py"), "--root", tmp,
                            "--train", "C1", "--test", "C3", "--epochs", "1", "--out", "cross"],
                           check=True, cwd=tmp)
            self.assertEqual(sentinel.read_bytes(), b"original")
            self.assertTrue((root / "cross" / "model.pt").is_file())
            d = root / "E-A"
            d.mkdir()
            (d / "clap.txt").write_text("0")
            writer = cv2.VideoWriter(str(d / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 180))
            self.assertTrue(writer.isOpened())
            for _ in range(4):
                writer.write(rng.integers(0, 256, (180, 320, 3), dtype=np.uint8))
            writer.release()
            subprocess.run([sys.executable, str(here / "extract_features.py"), "--root", tmp, "--take", "E-A",
                            "--model", "cross/model.pt", "--rois", str(here / "rois_A_loose.json"),
                            "--output", "new/features.npz"], check=True, cwd=tmp)
            self.assertFalse((d / "features.npz").exists())
            with np.load(root / "new" / "features.npz") as f:
                self.assertEqual(f["probs"].shape, (4, 2, 5))
                np.testing.assert_allclose(f["probs"].sum(2), 1, atol=1e-5)


class VisionTests(unittest.TestCase):
    def test_change_requires_local_support(self):
        from vision import detect, REACH
        signal = np.zeros((30, 5, 2), int)
        signal[12:20, 2, 1] = 55
        signal[12, 2, 0] = 50
        self.assertEqual(detect(signal), [[], []])
        signal[12, 1, 0] = 40
        self.assertEqual(detect(signal), [[(12, 20, REACH)], []])
        signal[12, 4, 0] = 40
        self.assertEqual(detect(signal), [[], []])

    def test_desk_and_pose(self):
        from vision import detect, POSE, DESK
        signal = np.zeros((30, 5, 2), int)
        signal[11, 0, 0] = 15
        signal[11, 1, 0] = 48
        signal[12:20, 0, 1] = 21
        signal[12:20, 1, 1] = 52
        signal[12:20, 3, 1] = 40
        self.assertEqual(detect(signal), [[(12, 20, DESK)], [(12, 20, POSE)]])

    def test_brief_motion_does_not_duplicate_a_pose(self):
        from vision import detect, POSE
        signal = np.zeros((30, 5, 2), int)
        signal[10:25, 0, 1] = 40
        signal[16:19, 0, 0] = 15
        self.assertEqual(detect(signal), [[(10, 25, POSE)], []])

    def test_wrong_actor_not_a_hit(self):
        from vision import audit
        rows, result = audit([[], [(2., 9., "motion")]],
                            [dict(seat=0, kind="R", target=1, t0=2, t1=10, suspicious=True)])
        self.assertEqual(result, [0, 1, 1, 1, 7.])
        self.assertEqual(len(rows), 2)

    def test_offline_run(self):
        from vision import process
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "E-C"
            f.mkdir()
            (f / "clap.txt").write_text("0.5")
            (f / "gt_corrected.csv").write_text("seat,kind,target,t0,t1\n1,R,2,24,35\n")
            writer = cv2.VideoWriter(str(f / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 2, (320, 180))
            self.assertTrue(writer.isOpened())
            for i in range(84):
                frame = np.zeros((180, 320, 3), np.uint8)
                if 48 <= i < 72:
                    frame[122:156, 38:198] = 210
                writer.write(frame)
            writer.release()
            self.assertEqual(process(f, root, False)[:5], ["E-C", 1, 1, 1, 0])
            self.assertTrue((root / "E-C_review.html").is_file())
            subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "render.py"),
                            "--take", "E-C", "--review", "--root", tmp, "--out", tmp,
                            "--rois", str(Path(__file__).resolve().parent / "rois_A_loose.json")], check=True)
            self.assertTrue((root / "E-C_review_annotated_H264.mp4").stat().st_size > 0)


class ShowcaseTests(unittest.TestCase):
    def test_boundaries_and_motion(self):
        from refine import refine, movement
        from projector import HEAD
        from vision import POSE, DESK
        t = np.arange(0, 80, .2)
        x = np.zeros((len(t),5))
        x[210:213,0] = 12
        x[210:213,1] = 2
        x[123,4] = 35
        x[125,3] = 15
        coarse = [[(24,38,POSE),(41,57,DESK)],[(30,46,DESK)]]
        flags = refine(coarse,t,x,80)
        self.assertEqual(flags[0][1], (42,58,HEAD))
        self.assertEqual(flags[1][0][0], 25)
        self.assertEqual(refine([[],[]], t, x,80), [[],[]])
        frames = np.zeros((12,108,193,3), np.uint8)
        frames[4:,35:70,45:90] = 200
        _, levels = movement(frames)
        self.assertEqual(levels[:4].sum(), 0)
        self.assertGreater(levels[4,0], .5)
        self.assertEqual(levels[:,1].sum(), 0)

    def test_demo_exports_without_script_feedback(self):
        import json
        from showcase import build, process
        from refine import cached_pose
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "build"
            out.mkdir()
            f = root/"E-C"
            f.mkdir()
            (f/"clap.txt").write_text("0.5")
            labels = f/"gt_corrected.csv"
            labels.write_text("seat,kind,target,t0,t1\n1,R,2,24,35\n")
            writer = cv2.VideoWriter(str(f/"video.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),5,(320,180))
            self.assertTrue(writer.isOpened())
            for i in range(210):
                frame = np.zeros((180,320,3),np.uint8)
                if 120 <= i < 180:
                    frame[122:156,38:198] = 210
                writer.write(frame)
            writer.release()
            times = np.arange(0,41.5,.2)
            p = np.zeros((len(times),2,5))
            p[:,:,2] = 1
            np.savez(f/"features.npz",t=times, probs=p)
            self.assertEqual(cached_pose(f/"features.npz",times,41.5)[15], ["INWARD","OUTWARD"])
            self.assertIsNone(cached_pose(f/"features.npz",times,44))
            build(root,"E-C",out)
            for name in ["START.html","comparison.csv","demo.mp4","full_review.mp4"]:
                self.assertGreater((out/name).stat().st_size,100)
            html = (out/"START.html").read_text(encoding="utf-8")
            self.assertNotIn("/*DATA*/null",html)
            orig = (out/"E-C_flags.csv").read_bytes()
            self.assertIn(b"Cross-desk",orig)
            labels.unlink()
            result = process(f,out)
            self.assertFalse(result["metrics"])
            self.assertEqual((out/"E-C_flags.csv").read_bytes(),orig)
