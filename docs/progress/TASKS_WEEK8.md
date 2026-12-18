# Week 8 Implementation Plan

**Project:** Vision-Based Worker Activity and Ergonomic Risk Recognition Using Construction Videos  
**Last updated:** 2026-07-27  
**Status:** Complete — held-out test, docs, final package.

---

## Week 8 — Goal

One-shot **held-out CWPV test** evaluation with the Week 7 frozen protocol, refresh documentation, and produce a final research package report + manuscript close-out. No hyperparameter tuning on test.

---

## Week 8 — Items

- [x] `docs/progress/TASKS_WEEK8.md` (this file)
- [x] Extract CWPV **test** features once (from MediaPipe; 133 `camera_1` clips)
- [x] CLI `eval-cwpv-test` using frozen model / freeze config
- [x] Update `README.md` for Weeks 4–8
- [x] Finalize `docs/manuscript_draft.md`
- [x] `reports/week8_final_package.md` (+ `build-week8-report`)
- [x] Tests for held-out eval path
- [x] `pytest tests/ -q` (**80 passed**)

### Acceptance

- [x] Held-out test metrics written once under `reports/cwpv_heldout_test.md`
- [x] README lists all major CLIs and workstreams
- [x] Manuscript has abstract, methods, results, limitations, future work
- [x] Final package links Weeks 4–8 artifacts; asserts test unused for training

### Results (2026-07-27)

| Split | Videos (`camera_1`) | RF accuracy | RF macro-F1 |
|-------|--------------------:|------------:|------------:|
| Validation (ref) | 99 | 0.980 | 0.976 |
| **Held-out test** | **133** | **0.940** | **0.914** |

Artifacts: `data/processed/cwpv/features_test.parquet`, `reports/cwpv_heldout_test.md`, `reports/week8_final_package.md`, `docs/progress/WEEK8_CLOSEOUT.md`.

---

## Commands

```powershell
$env:RULA_DATA_ROOT = "C:\path\to\datasets\RULA"
python -m worker_activity extract-cwpv-features --splits test --view camera_1
python -m worker_activity eval-cwpv-test
python -m worker_activity build-week8-report
pytest tests/ -q
```
