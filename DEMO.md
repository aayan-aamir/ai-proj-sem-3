# Presenting the exam review prototype

## Opening explanation

> We recorded staged exam behaviour at two seats. A CNN trained from scratch estimates five poses. We map left and right relative to each seat, then a hidden Markov model uses the sequence of poses and movement. The output is a queue of intervals for a person to inspect. The system cannot determine intent.

## What to show in two minutes

1. Open the generated review page and select the aligned E-C video. Start with the full queue and the exploratory filter off. Select a review interval and explain what the camera can actually see.
2. At the same moment, switch between the HMM and Review modes. Shared desk motion can come from either seat. Review also requires sustained local posture evidence, or a head-down pose together with elevated desk-area motion. A lean label alone has no direction.
3. Open the E-B false-alarm chart. E-B is the clean recording, so every interval costs reviewer time. Report both the count and summed duration across seats.
4. Show E-C results from the same run. Include a missed or incorrect interval from the audit. Compare with rules and the pose-only ablation. Keep model settings fixed after E-A calibration.

## How to answer questions

**Why can pose accuracy be high while the alerts are poor?** A pose test labels individual calibration crops. The exam task needs the correct seat, context and time. Writing with a tilted head can resemble a lean. The combined CNN's test uses the last 30% of each pose segment with a 1.5-second gap. Report C1 to C3 and C3 to C1 separately as cross-take tests.

**What does the timeline mean?** The HMM uses forward filtering or Viterbi decoding, chosen on E-A. Review takes the smaller of the smoothed forward score and the strongest local cue. It uses a centred 1.4-second window, so it is an offline method. The score is a ranking aid. It is not a probability of cheating. Minimum duration and cutoff are selected on E-A. All methods use the same interval merging rule.

**How is a hit counted?** The original measure allows one second early and two seconds late. Either participant in a reach may count. One long alert can touch multiple events. The actor audit requires one distinct interval per event on the scripted actor, at least one second of actual overlap, and no padding. Neither measure proves that the stated reason was correct. T, L, R and U denote turn, lean, reach and under-desk actions.

**Why report two false-alarm measures?** A single long interval may overlap a true event for only a moment. Count-based precision can reward it, while false seat-seconds expose the time a reviewer spends outside labelled windows. If both seats are flagged for five seconds that is ten seat-seconds.

**Which data informed development?** Fit the HMM and select thresholds on E-A. E-B is a clean control and E-C is a scripted comparison. Existing E-C errors were inspected during development. A fresh recording would be needed for an untouched final test. With two participants, a fixed camera, partially hidden hands and very few events, these results do not establish performance in a real exam hall.

## Pre-submission check

- Verify the time origin against the clap, video orientation and seat order. Use the same run for the video, plots and tables.
- Check both missing events and false alerts. If the new method loses recall, report the tradeoff explicitly. The exploratory player filter changes only the displayed queue.
- Report a dash for recall when there are no positives. Keep the source recordings private. Confirm that the presentation copy plays on the classroom computer.
