# Follow-up: why the phone score was 20%

Written 2026-12-24, after the summer project ended. The poster, abstract and the numbers in [RESULTS.md](RESULTS.md) are unchanged. This page records what was learned since.

## The phone clips could not test the model fairly

Checked from the saved poses and the annotated copies of the 10 clips.

| Clip | Sampled frames with a pose | Windows | What the video shows |
|---|---:|---:|---|
| carrying_01 | 43% | 7 | Walking with a box, head out of frame |
| carrying_02 | 57% | 3 | Walking with a box, head out of frame |
| kneeling_01 | 99% | 6 | On hands and knees, side view |
| kneeling_02 | 100% | 4 | On hands and knees, side view |
| lifting_lowering_01 | 75% | 7 | Squat and lift, head out of frame when standing |
| lifting_lowering_02 | 61% | 1 | Squat and lift, head out of frame when standing |
| overhead_work_reaching_01 | 1% | **0** | From behind, head and hands out of frame |
| overhead_work_reaching_02 | 25% | **0** | From behind, head and hands out of frame |
| squatting_01 | 72% | 6 | Squats with standing in between |
| squatting_02 | 77% | 1 | One squat, with standing before and after |

- **Two clips had no windows**, both overhead work. They run 6 seconds or more, so length was not the reason: MediaPipe found a person in 2 and 22 sampled frames. The missing features were filled with zeros and scored anyway.
- **The camera was too low and too close.** Head and hands leave the frame whenever the person stands.
- **Carrying does not match.** CWPV carrying is moving bricks from side to front while squatting (M7) or leaning (M8). The phone clips show walking with a box, which CWPV does not contain.
- **Kneeling matches loosely.** CWPV M6 is kneeling while hammering. The phone clips are on hands and knees.
- **Squatting and lifting match in kind**, but include standing.

Median CWPV clips have a pose in every sampled frame.

## The features also depended on framing

[`body_centered_features.py`](../src/worker_activity/features/body_centered_features.py) corrects for video shape, centres on the hips, scales by torso length, measures speed per second and drops counts and positions.

To test filming alone, the same CWPV skeletons were re-framed in software. Random Forest, 561 train and validation clips, 6-fold by participant, trained on clips as recorded. The held-out test split was not used.

| Condition | Original accuracy (macro-F1) | Body-centred accuracy (macro-F1) |
|---|---:|---:|
| As recorded | 96.6% (0.950) | 96.8% (0.956) |
| Portrait frame | 85.7% (0.820) | **96.8% (0.956)** |
| Closer and off-centre | 87.2% (0.834) | **96.8% (0.956)** |
| Middle 4 seconds only | 71.3% (0.719) | 69.2% (0.632) |

The two framing rows match "as recorded" by design: the features cancel those changes, and the tests check it. Re-framing moves a finished skeleton, so it does not include the pose errors a real crop would cause. Short clips remain a weakness of both feature sets.

Reproduce with `python -m worker_activity evaluate-framing-robustness` (about 4 minutes on 4 cores, needs the CWPV poses).

## The phone score is still not usable

On the same 10 clips the new features got 3 or 4 right, depending on the random seed, against 2 originally. That is too few clips, with the faults above, to claim an improvement. A version that voted across windows was also tried; it was weaker on CWPV (90.2%) and got 0 of 10 on the phone clips.

## Next

1. Film new phone clips that match the CWPV motions with the whole body in frame, and keep them as a final test.
2. Train on all four CWPV cameras. Only `camera_1` poses exist so far, and most phone clips are side views.
3. Train on short sections of clips to fix the 4-second weakness.
