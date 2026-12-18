# Results

The numbers below are copied from documents in this repository. The generated reports, features, models and per-video predictions are gitignored, so they cannot be checked from a fresh clone without rerunning the pipeline. Per-class scores are left out because they appear only in those generated files.

## Activity classification

Five classes: carrying, kneeling, lifting or lowering, overhead work, squatting.

| Evaluation | Model | Videos | Accuracy | Macro-F1 | Source |
|---|---|---:|---:|---:|---|
| CWPV validation | Logistic Regression | 99 | 0.929 | 0.906 | [Week 4](progress/TASKS_WEEK4.md) |
| CWPV validation | Random Forest | 99 | 0.980 | 0.976 | [Week 4](progress/TASKS_WEEK4.md), [Week 8](progress/TASKS_WEEK8.md) |
| **CWPV held-out test** | **Random Forest** | **133** | **0.940** | **0.914** | [Week 8](progress/TASKS_WEEK8.md), [manuscript](manuscript_draft.md) |
| Smartphone clips | Logistic Regression | 10 | 0.100 | 0.067 | [Week 5](progress/TASKS_WEEK5.md) |
| **Smartphone clips** | **Random Forest** | **10** | **0.200** | **0.114** | [Week 5](progress/TASKS_WEEK5.md), [manuscript](manuscript_draft.md) |

The smartphone test was run on 2026-07-21. The baseline models were retrained in Week 7 with the same validation scores, and the held-out test was run after that. The smartphone scores were not recorded again after the retrain.

## Split definition

CWPV has 21 participants, 8 scripted motions and 4 camera views ([Week 4](progress/TASKS_WEEK4.md), [dataset decisions](DATASET_DECISIONS.md)). Splits are by participant, so nobody appears in more than one split.

| Split | Participants | Videos, all cameras | Videos, `camera_1` |
|---|---:|---:|---:|
| Train | 14 | 1848 | 462 |
| Validation | 3 | 396 | 99 |
| Test | 4 | 529 | 133 |

- Video counts are from [Week 4](progress/TASKS_WEEK4.md) and [Week 8](progress/TASKS_WEEK8.md).
- Participant counts are not recorded in a document. They are calculated from the 21 participants and the 70/15/15 rule with seed 42 in [`cml_baseline.py`](../src/worker_activity/data/cml_baseline.py), which the CWPV split also uses. The video counts are in the same proportions.
- All reported scores use `camera_1` only.
- The eight motions map to five classes in [`label_map_cwpv.yaml`](../configs/label_map_cwpv.yaml). That mapping is marked provisional.

The model and features were fixed in [`experiment_freeze_week7.yaml`](../configs/experiment_freeze_week7.yaml) before the test split was scored. The [manuscript](manuscript_draft.md) records that the test was run once.

## Feature ablations

Random Forest on the validation split, from [Week 7](progress/TASKS_WEEK7.md). The test split was not used to choose between these.

| Feature set | Accuracy | Macro-F1 |
|---|---:|---:|
| Full (frozen model) | 0.980 | 0.976 |
| Angles | 0.960 | 0.958 |
| Kinematics | 0.970 | 0.951 |
| Angles and kinematics | 0.980 | 0.984 |
| Sequence only | 0.939 | 0.945 |
| Window only | 0.990 | 0.992 |

Window-only features scored slightly higher on validation. The full set was kept as the baseline that had already been established.

## Limitations

- The smartphone test has 10 clips, so each clip moves accuracy by 10 points. Uniform guessing over five classes would also give 20%.
- The cause of the smartphone drop is not established. Week 6 notes list short clips, framing, lighting, self-demonstrated motion and a single view as possible factors ([handoff](progress/WEEK6_HANDOFF.md)).
- The held-out test covers four people performing scripted motions in the same dataset. It does not measure performance on real job sites.
- Each score is from a single split. There are no confidence intervals or repeated splits.
- Posture indicators and zone events have not been scored against ground truth in this repository.
