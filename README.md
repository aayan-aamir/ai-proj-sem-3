# Classroom Exam Behaviour Monitoring · CS-272

This prototype proposes short intervals for human review in a staged, two-seat exam. It estimates visible posture and movement. A flag cannot establish cheating or intent.

## Presentation edition

From your existing project directory on Windows, with your Python environment active, use a fresh worktree to keep the earlier demo.

```powershell
git fetch origin exam-review
git worktree add --detach ../exam-showcase FETCH_HEAD
python -m pip install imageio-ffmpeg
python ../exam-showcase/showcase.py --root data
```

If already on this version, use `python showcase.py --root data`. Open **START.html** in the new **review_runs/showcase-…** folder. Keep **demo.mp4** and **full_review.mp4** alongside it. The presentation runs offline. See [WALKTHROUGH.md](WALKTHROUGH.md) for the explanation, limitations and viva questions.

The five-sample-per-second refinement keeps the original two-second candidate detector and uses movement peaks to adjust boundaries. The comparison CSV shows both passes including timing errors. The optional CNN display uses existing matching feature archives. Use `--no-cnn` to disable it, `--metrics-only` to skip encoding or `--take E-A` to present a different recording. Do not share private recordings or results publicly.

## Check the video directly

Run in your project directory with the existing Python environment. For this branch use the following commands.

```powershell
python -m pip install imageio-ffmpeg
python vision.py --root data
```

Open the newest `review_runs/vision-*/E-C_review_annotated_H264.mp4`. For a faster check use `--no-video`, open `E-C_review.html` and select the original aligned `data/E-C/video.mp4`. The page and queue work offline. Check each cue against the visible movement. The audit CSV reports overlap in seconds and intersection over union for each label. The matching rule requires the original seat, a distinct alert and at least one second of overlap. A match measures timing only. An unmatched alert can also be a duplicate. The outside-label duration counts the extra time on partially correct alerts too.

This is an experimental, fixed-camera change detector, separate from the CNN/HMM comparison below. It samples every two seconds after the clap, uses the first ten samples as normal references and checks sustained changes in the two head and desk regions and the central strip. A shared change needs a stronger local onset at one seat. Desk stillness cannot show what happened under the table. The thumbnail dimensions and thresholds were developed using these recordings including E-C and E-B. Results are descriptive, not independent test estimates. Repositioning the camera, lighting changes, ordinary stillness, occlusion and short events can all lead to errors. Keep the first 20 seconds normal. Verify with a fresh recording and label it before inspecting the output.

Inputs are the aligned landscape `video.mp4`, `clap.txt` in seconds and optionally `gt_corrected.csv` per take. Predictions are written before reading labels. The default also checks E-B as a normal control when present. Run `python vision.py --root data --take E-A --no-video` for another comparison or substitute a new folder name. Unlabelled new recordings have no accuracy score. Outputs stay in a fresh directory. Keep videos and generated results private.

## Original CNN, HMM and rules comparison

Use Python 3.11 in the existing project environment. From the folder containing the original `data` directory, run the following if this branch is already checked out.

```powershell
python review.py --root data
```

To keep your current checkout untouched, run these commands once from your original project instead.

```powershell
git fetch origin exam-review
git worktree add --detach ../exam-review origin/exam-review
python ../exam-review/review.py --root data
```

For a downloaded ZIP, extract the folder, then run its `review.py` with the full path to your existing data directory after `--root`. Do not put the recordings on GitHub.

Each run creates a new timestamped directory under `review_runs` in the working directory. It leaves existing data, results and checkpoints intact. Open **report.html** first (print to PDF for a shareable report), then **review.html** and select the original aligned **E-C/video.mp4**. The page runs offline and includes the output CSV data. Switch models at the same video time. Click an alert for two seconds of context. The independent **E-C_review_annotated.mp4** is a silent copy for a projector.

If you have only old results, open the repository copy of **review.html** directly in a browser. Select the aligned video, the corresponding flags CSV and optionally the corrected CSV. Enter the seconds in clap.txt. This mode replays recorded intervals without inference.

### Inputs and alternatives

| Mode | Files under data/ | Purpose |
|---|---|---|
| Default | E-A, E-B and E-C each need features.npz. E-A and E-C also need gt_corrected.csv. E-C needs video.mp4 and clap.txt for export. | Reuse the existing CNN outputs and recompute temporal decisions. |
| `--no-video` | Same inputs, E-C video and clap optional for cached metrics | Skip encoding. Enter the clap manually in the player if missing. |
| `--model model.pt` | Replace the three feature archives with each take's video.mp4 and clap.txt. Keep both corrected CSVs. | Extract into a fresh directory using a known checkpoint. |
| `--rebuild` | Same recordings and labels as model mode plus C1/crops.npz and C3/crops.npz. E-A/weak.npz is optional. | Run both cross-take experiments, train the combined CNN and re-extract all exam features. |

Use **--rebuild** for a final experiment if the old model's provenance is unclear. The older command sequence could replace the combined checkpoint with the last cross-take checkpoint. The default path cannot repair a stale feature archive. Review the optional weak labels before using them. The original script assigns a down label to many ordinary frames. New experiments record which extra take was used.

### Files for the demo

- **E-C_review_timeline.png** plots the evidence score, threshold, scripted events and flagged intervals. **E-C_review_ranked.csv** orders them by mean score then duration.
- **E-C_review_audit.csv** pairs alerts to scripted actors. Empty match times mean a miss. **metrics.csv** includes recall by behaviour, false flags per student-minute and false seat-seconds.
- **E-C_false_alarms.png** and **E-B_false_alarms.png** compare counts and duration. **method_comparison.png** compares recall and precision with motion.
- **run_info.json** lists the data splits and per-seat movement thresholds. See [DEMO.md](DEMO.md) for limitations and how to explain the results.

## Setup for a fresh environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v test_review
```

Tests create temporary synthetic data. The CNN smoke test needs PyTorch and scikit-learn. It checks that a cross-session checkpoint cannot overwrite the combined checkpoint, then loads it for extraction.

## Optional recording and calibration

Put each take in `data/<TAKE>/video.mp4` (TAKE = C1, E-A, E-B, C3, E-C).
For each take: start the phone recording, then run

```
python cue_player.py --take C1  --seats 2      # 3 min, poses
python cue_player.py --take E-A --seats 2      # 8 min, scripted exam
python cue_player.py --take E-B --seats 2      # 4 min, clean exam
(swap seats, change a layer)
python cue_player.py --take C3  --seats 2
python cue_player.py --take E-C --seats 2
```
Press Enter. It counts "three, two, one", beeps: **everyone claps once at the beep** (time 0). Cues are spoken
and logged to `data/<TAKE>/cues.csv`. Keep the speaker loud and next to the phone. Stop the phone 20 s after it finishes.
Human director instead: `python cue_player.py --take E-A --seats 3 --print` prints the cue sheet to read out.
Use `--seats 3` or `--seats 4` when you have more actors (4 seats = the printed director PDF table).

Phone: 1080p, locked focus/exposure, tripod never moved. Copy the file to `data/<TAKE>/video.mp4`.
If the clap is not detected from the audio, write its time in seconds into `data/<TAKE>/clap.txt`.


For the original recordings, use the aligned C3 and E-C videos and the supplied seat layout. Only use align_video.py on a separate raw working copy if needed. It changes the video files in place. Correct event times against the clap before evaluation.

```powershell
python extract_crops.py --take C1 --rois rois_A_loose.json
python extract_crops.py --take C3 --rois rois_A_loose.json
python review.py --root data --rebuild
```

Do not redistribute recordings, checkpoints, derived feature files, or generated review pages without permission.
