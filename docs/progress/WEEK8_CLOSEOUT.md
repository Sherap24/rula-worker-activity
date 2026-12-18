# Project Close-Out — Weeks 7–8

**Project:** Vision-Based Worker Activity and Ergonomic Risk Recognition Using Construction Videos  
**Repo:** https://github.com/Sherap24/rula-worker-activity  
**Last updated:** 2026-07-27  

## What shipped

| Week | Deliverable |
|------|-------------|
| 7 | Feature ablations, val error analysis, freeze protocol (`configs/experiment_freeze_week7.yaml`) |
| 8 | One-shot held-out test eval, README refresh, manuscript draft, final package report |

CMA comparison: **deferred** (not downloaded).

## Key CLIs

```powershell
$env:RULA_DATA_ROOT = "C:\path\to\datasets\RULA"
python -m worker_activity run-cwpv-ablations
python -m worker_activity analyze-cwpv-errors
python -m worker_activity extract-cwpv-features --splits test --view camera_1
python -m worker_activity eval-cwpv-test
python -m worker_activity build-week8-report
```

## Documents

- `docs/manuscript_draft.md`
- `reports/week7_ablations.md`, `reports/week7_error_analysis.md`, `reports/week7_protocol_freeze.md`
- `reports/cwpv_heldout_test.md`, `reports/week8_final_package.md`
- `docs/progress/TASKS_WEEK7.md`, `docs/progress/TASKS_WEEK8.md`
