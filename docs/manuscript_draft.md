# Vision-Based Worker Activity and Ergonomic Risk Recognition Using Construction Videos

**Manuscript draft (research software package close-out)**  
**Status:** Draft for internal review — Weeks 2–8  
**Last updated:** 2026-07-27

---

## Abstract

This project develops an interpretable pose-and-movement pipeline that converts ordinary construction and smartphone video into (A) worker activity class predictions, (B) screening-level ergonomic posture indicators, and (C) restricted-zone entry/exit events. Using MediaPipe Pose landmarks and classical classifiers on the CWPV multi-view dataset, a Random Forest baseline reaches strong subject-disjoint validation performance (~0.98 accuracy / macro-F1 on `camera_1`). Domain transfer to self-filmed smartphone clips is weak (~0.10–0.20 accuracy), documenting a practical generalization gap. Ergonomic rules and demo zone polygons provide complementary, non-class outputs. A frozen protocol enables one-shot held-out CWPV test evaluation without test-set tuning.

## 1. Introduction / contributions

1. Reproducible data foundation for CML (skeleton) and CWPV (video) with subject-disjoint splits and leakage audits.
2. End-to-end MediaPipe → kinematic features → LR/RF activity baselines with held-out test discipline.
3. Documented smartphone domain-transfer evaluation (eval-only; no phone fine-tuning in primary protocol).
4. Screening-level ergonomic duration/frequency indicators and configurable zone-event detection kept separate from activity labels.
5. Week 7 feature ablations and Week 8 frozen held-out evaluation + research package report.

## 2. Methods

### 2.1 Data

- **CML:** 3D skeleton library for early activity baselines (not MediaPipe).
- **CWPV:** Primary video source; motions mapped provisionally to taxonomy classes; **subject-disjoint** train/validation/test.
- **Local smartphone:** 10 short clips for domain-transfer stress test only.
- **CMA:** Registered but **not downloaded**; comparison deferred.

### 2.2 Pose and features

MediaPipe Pose landmarks → joint angles, hip-center motion, head height, visibility stats, plus sliding-window aggregates (`window_size=30`, `stride=15`).

### 2.3 Activity models (stream A)

Logistic Regression (scaled) and Random Forest (`n_estimators=200`, `random_state=42`) trained on CWPV train features; validated on validation only.

### 2.4 Ergonomics and zones (streams B/C)

Rule-based trunk/knee/overhead indicators and body-center point-in-polygon events. Outputs are screening/events — **not** activity classes and **not** certified assessments.

## 3. Experimental setup

- Seed: 42 (`configs/cwpv_baseline_classifier.yaml`, freeze config).
- View used for primary baselines: `camera_1`.
- Freeze: `configs/experiment_freeze_week7.yaml` (RF + full features).
- Test used **once** after freeze (`eval-cwpv-test`).

## 4. Results

| Experiment | Metric | Value |
|------------|--------|------:|
| CWPV val LR | acc / macro-F1 | 0.929 / 0.906 |
| CWPV val RF (frozen) | acc / macro-F1 | 0.980 / 0.976 |
| Ablation RF window_only (val) | acc / macro-F1 | 0.990 / 0.992 |
| Ablation RF angles_kinematics (val) | acc / macro-F1 | 0.980 / 0.984 |
| Phone domain transfer RF | acc / macro-F1 | ~0.20 / ~0.11 |
| **CWPV held-out test RF** | **acc / macro-F1** | **0.940 / 0.914** |

Sources: `outputs/models/cwpv_baseline_meta.yaml`, `reports/week7_ablations.md`, `reports/domain_transfer_smartphone.md`, `reports/cwpv_heldout_test.md`, `reports/week6_end_to_end.md`.

Held-out test: 133 subject-disjoint `camera_1` videos; evaluated once after Week 7 freeze (no test tuning).

## 5. Limitations

- Taxonomy / CWPV motion mapping remains provisional.
- Phone clips are short/self-demo; capture protocol may confound domain gap.
- Demo zone polygons are not surveyed jobsite geometry.
- Single primary camera view for large-scale features; multi-camera optional.
- No CMA RGB baseline in this package.
- Screening indicators are geometry proxies only.

## 6. Future work

- Improved phone capture protocol and optional light adaptation (still protect test).
- Multi-view CWPV features (`camera_2`–`4`).
- Optional CMA comparison if data access is resolved.
- Confidence-aware unknown class and multi-worker tracking (stretch).

## 7. Reproducibility

See `README.md` and `reports/week8_final_package.md` for CLI sequence. Editable install: `pip install -e ".[dev]"`. Data root: `RULA_DATA_ROOT`.

## 8. Ethics note

Do not present outputs as certified safety compliance or medical ergonomic assessment. Respect dataset licenses (CC BY 4.0 for CML/CWPV).
