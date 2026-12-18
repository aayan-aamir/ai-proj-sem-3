# Classroom Exam Behaviour Monitoring (CS-272)

Everything runs on a normal laptop CPU. Python 3.11. Footage never leaves your machine.

## Setup (once)
```
python -m venv venv
venv\Scripts\activate            (Mac/Linux: source venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 0. Smoke test on FAKE data (do this first, ~5 min)
```
python make_synthetic.py --seats 2 --root data_synth
python extract_crops.py --take C1 --root data_synth --rois data_synth/rois.json
python extract_crops.py --take C3 --root data_synth --rois data_synth/rois.json
python train_cnn.py --train C1 --test C3 --root data_synth
python extract_features.py --take E-A --root data_synth --rois data_synth/rois.json
python extract_features.py --take E-B --root data_synth --rois data_synth/rois.json
python extract_features.py --take E-C --root data_synth --rois data_synth/rois.json
python evaluate.py --root data_synth
python render.py --take E-C --root data_synth --rois data_synth/rois.json
```
If this runs, your install is fine. The numbers mean nothing (fake data). Delete `results/` and `model.pt` afterwards.

## 1. Recording day (laptop speaks the cues)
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

## 2. Pipeline on the real data (what was actually run on the 5 recordings)
```
(phones record sideways) ffmpeg -i in.mp4 -vf transpose=2 ...        # rotate to upright, see README note below
python align_video.py --take C3  --ref C1       # camera was bumped between takes: register C3 and E-C to the C1 view
python align_video.py --take E-C --ref C1
python make_cues.py                             # cue files for the hand-read script
#   data/E-A/gt_corrected.csv and data/E-C/gt_corrected.csv = real action times fixed by watching the videos
python extract_crops.py --take C1 --rois rois_A_loose.json
python extract_crops.py --take C3 --rois rois_A_loose.json
python extract_weak_crops.py --take E-A --rois rois_A_loose.json          # tuning take only
python train_cnn.py --train C1 C3 --extra E-A                              # -> model.pt, results/cnn_*
python train_cnn.py --train C1 --test C3 --out results/cross_C1_to_C3      # honest cross-take test
python train_cnn.py --train C3 --test C1 --out results/cross_C3_to_C1
for t in E-A E-B E-C: python extract_features.py --take $t --rois rois_A_loose.json
python evaluate.py --tune E-A --test E-C --clean E-B                       # -> results/summary.md, metrics.csv, timelines
python render.py --take E-C --rois rois_A_loose.json                       # -> results/E-C_annotated.mp4
```
The seat boxes are in `rois_A_loose.json` (copied to `rois.json`). Videos are not included (privacy).

## What each file does
- cue_player.py / schedule.py: spoken cues and the action timetable (the ground truth)
- pick_rois.py: seat regions (stage 1). extract_crops.py: labelled crops from the pose takes
- cnn.py, train_cnn.py: orientation CNN from scratch (5 classes), augmentation, class balancing
- extract_features.py: CNN probabilities + Farneback optical flow + frame differencing
- hmm.py: HMM (3 states, Viterbi, forward filtering) in numpy. rules.py: rule-based baseline
- evaluate.py: tuning, test metrics, false-positive rate, HMM vs rules, motion ablation, timelines, reasons for each flag
- render.py: annotated review video
