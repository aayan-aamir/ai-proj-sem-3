# Exam behaviour review | Presenter notes

## Run the demonstration

Use the aligned video.mp4 and clap.txt for each take in your existing data folder. The opening 20 seconds should show ordinary activity. Start with the same two-seat camera framing as the staged library experiment.

```powershell
python -m pip install numpy opencv-python imageio-ffmpeg
python showcase.py --root data
```

If your code is in another worktree, use its path to showcase.py and run the command from the folder containing data. Open START.html inside the new review_runs/showcase folder. Keep the two MP4 files beside it. Use the arrow keys and press F11 in the browser. If the browser blocks playback, open demo.mp4 directly. The full recording is full_review.mp4. Both are silent, so you can narrate. Keep the footage and output folder private.

## A two-minute explanation

**Opening.** “I wanted to make a long staged exam recording easier to check. The system points to a seat, a time window and an observable movement. A teacher still needs to watch the context.”

**Play the excerpts.** “The clock is seconds and minutes relative to a clap used for alignment. The blue bars show changes in the head region. They can move during normal writing. Green means no active alert. Amber means review the highlighted region. Each excerpt keeps the original clock, so it jumps when the video cuts.”

**Show the reach.** “Watch which arm moves across the table. The centre is shared, so I compare the local changes at both seats before assigning the cue. If the strengths are close, I skip that assignment. One student can have a posture alert while the other has a desk alert.”

**Open the audit.** “The first pass is deliberately conservative. The finer pass checks movement at five samples per second around its proposed intervals. I score the result against a separate file of scripted times. A timing match alone cannot verify the action.”

**Close.** Show the control row, a weak or missed example and the extra seconds. “The camera cannot see through a desk or tell why someone turned. My next test would use an unseen recording with fixed settings and independent annotations.”

## Code walkthrough

1. In cnn.py, OrientNet standardises the grayscale crop and applies four convolution, batch normalisation, ReLU and pooling blocks. Global average pooling, dropout and a linear classifier produce five logits. train_cnn.py learns from pose crops with weighted cross entropy. extract_features.py applies softmax, saves pose probabilities and records gap flow and desk-area changes. The label left is the student's left. For Seat 1 it points towards Seat 2.
2. In hmm.py, the original experiment represents focused, distracted and suspicious as three hidden states. Transition probabilities model persistence. Gaussian likelihoods describe the feature vectors, with a mixture for different suspicious examples. Forward filtering uses evidence so far, while Viterbi finds a likely sequence. The separate review.py command runs this experiment and the rules comparison. The HMM does not generate the showcase alerts.
3. In vision.py, sample decodes the aligned recording with OpenCV. distances compares small patches using the average absolute pixel difference. For each patch the closest of ten ordinary reference images is its baseline. detect considers sustained head displacement, a change across the centre with local support, and a changed desk followed by stillness.
4. In refine.py, analyse preserves the original two-second sample grid. movement also measures changes at 0.2-second intervals. A centred comparison looks 0.4 seconds either side for timing. A separate trailing comparison drives the motion meter. refine moves candidate starts and ends toward nearby peaks. After a lean, an isolated head change with little desk movement can replace an ambiguous desk cue. It cannot recover a completely missing candidate.
5. In projector.py, draw overlays two panels and fixed evidence windows. The blue meter is scaled movement, not a probability. The optional CNN label averages roughly half a second of cached probabilities and says uncertain below 0.65. Only use features.npz from the same aligned take. A length check cannot establish provenance. Use --no-cnn if unsure. The display is separate from the decision rule.
6. In showcase.py, predictions and exports precede evaluation. The code reads gt_corrected.csv for scoring. The designated E-B control is treated as empty when it has no label file. Every other unlabelled take is left unscored. The clip selector includes the opening, alert onsets and a quiet gap when available. It never filters by whether a prediction was right.

## Questions to practise

**Is this real time?** No. A finer sample grid improves timing on playback. The program uses later frames and cannot promise a live response within 0.2 seconds.

**Why keep a CNN and a rule-based detector?** The CNN classifies orientation. It can mistake ordinary writing for a lean and cannot directly see an extended arm outside its crop. Regional comparisons add an interpretable observation for a fixed camera. Compare both methods honestly. If asked to show the original learned pipeline, open its separate review report.

**How do you measure success?** Each alert can match one scripted event on the same seat with at least one second of overlap. Divide matches by scripted events for recall and by alerts for precision when the denominators exist. For the clean recording, report counts and time. IoU is intersection divided by union. An alert from 10 to 20 seconds against a label from 15 to 25 scores 5/15. Start error is the absolute difference between matched start times. Misses are counted separately.

**Can it flag innocence?** Green means the detector found no sustained alert. An amber cue is a request for human review. Neither proves guilt or innocence. The program does not identify people.

**Where will this fail?** New camera angles, changed lighting, a poor opening reference, blocked hands and brief glances can change the output. These staged examples influenced the design. Their metrics describe these recordings only. Retain false alarms and misses in the presentation.
