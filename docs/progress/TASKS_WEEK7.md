# Week 7 Implementation Plan

**Project:** Vision-Based Worker Activity and Ergonomic Risk Recognition Using Construction Videos  
**Last updated:** 2026-07-27  
**Status:** Complete — ablations, error analysis, protocol freeze (CMA deferred).

---

## Week 7 — Goal

Refine the CWPV pose baseline with **feature-set ablations** and **error analysis** on validation only. Freeze the experiment protocol for Week 8 held-out test. Do **not** use CWPV test for tuning. CMA comparison deferred (dataset not downloaded).

---

## Week 7 — Items

- [x] `docs/progress/TASKS_WEEK7.md` (this file)
- [x] `configs/cwpv_ablations.yaml` + `configs/experiment_freeze_week7.yaml`
- [x] `src/worker_activity/models/ablations.py` + CLI `run-cwpv-ablations`
- [x] Error analysis CLI `analyze-cwpv-errors`
- [x] Reports: `week7_ablations.md`, `week7_error_analysis.md`, `week7_protocol_freeze.md`
- [x] Manuscript draft: `docs/manuscript_draft.md`
- [x] Unit tests for feature-subset selection
- [x] Retrain full baseline so reports match saved models

### Acceptance

- [x] Ablation table on CWPV validation (angles / kinematics / seq / window / full)
- [x] Per-class / confusion-style error analysis from val predictions
- [x] Freeze config naming seed, model, feature set, view
- [x] Test split never used for training or ablation selection

### Results (2026-07-27)

Baseline validation (retrained): LR 0.929 / 0.906; **RF 0.980 / 0.976**.

| Feature set | RF val acc | RF val macro-F1 |
|-------------|----------:|----------------:|
| full | 0.980 | 0.976 |
| angles | 0.960 | 0.958 |
| kinematics | 0.970 | 0.951 |
| angles_kinematics | 0.980 | 0.984 |
| sequence_only | 0.939 | 0.945 |
| window_only | 0.990 | 0.992 |

Freeze: RF + **full** features (`configs/experiment_freeze_week7.yaml`) — window_only is slightly higher on val but full is the stable protocol baseline; no test used for selection.

---

## Commands

```powershell
$env:RULA_DATA_ROOT = "C:\path\to\datasets\RULA"
python -m worker_activity train-cwpv-baseline
python -m worker_activity run-cwpv-ablations
python -m worker_activity analyze-cwpv-errors
pytest tests/ -q
```
