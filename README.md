# Vision-Based Worker Activity and Ergonomic Risk Recognition

Research software for classifying construction worker activities and producing screening-level ergonomic indicators and zone events from site / smartphone video.

**Status:** Weeks 2–8 complete (foundation → pose → baselines → phone transfer → ergonomics/zones → ablations → held-out test + docs).

## Scope

Three **separate** workstreams:

| Stream | Description |
|--------|-------------|
| **A Activity recognition** | CWPV pose features → LR/RF classes (test held out until Week 8) |
| **B Ergonomic screening** | Posture duration/frequency indicators — not activity classes |
| **C Zone events** | Restricted-area polygon crossings — events, not classes |

## Important: data location

Large datasets live **outside** OneDrive under `RULA_DATA_ROOT`:

```powershell
$env:RULA_DATA_ROOT = "C:\Users\asahi\Datasets\RULA"
```

| Dataset | Role | Local status |
|---------|------|--------------|
| [CML](https://doi.org/10.6084/m9.figshare.20480787) | 3D skeleton baselines | Used Weeks 2–3 |
| [CWPV](https://doi.org/10.6084/m9.figshare.27907818) | Primary video + pose | Full extract; `camera_1` features |
| Local smartphone | Domain-transfer eval only | 10 clips |
| CMA | Optional RGB comparison | **Deferred** (not downloaded) |

## Setup

Requires **Python 3.10–3.12**.

```powershell
cd C:\Users\asahi\OneDrive\Desktop\RULA\Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item configs\paths.example.yaml configs\paths.yaml
Copy-Item .env.example .env
```

## Core CLI commands

```powershell
# Foundation
python -m worker_activity show-sources
python -m worker_activity validate-config
python -m worker_activity build-inventory
python -m worker_activity build-cwpv-baseline

# Activity (A)
python -m worker_activity extract-cwpv-features --view camera_1
python -m worker_activity train-cwpv-baseline
python -m worker_activity run-cwpv-ablations
python -m worker_activity analyze-cwpv-errors
python -m worker_activity extract-cwpv-features --splits test --view camera_1
python -m worker_activity eval-cwpv-test

# Phone domain transfer
python -m worker_activity extract-smartphone-features
python -m worker_activity evaluate-domain-transfer

# Ergonomics (B) + zones (C)
python -m worker_activity screen-ergonomics
python -m worker_activity detect-zone-events
python -m worker_activity build-week6-report

# Close-out
python -m worker_activity build-week8-report
pytest tests/ -q
```

| Command | Purpose |
|---------|---------|
| `extract-cwpv-features` | Pose + kinematic features (`--splits test` for held-out) |
| `train-cwpv-baseline` | Train LR/RF on train; eval validation |
| `run-cwpv-ablations` | Week 7 feature-set ablations (val only) |
| `analyze-cwpv-errors` | Validation confusion / per-class errors |
| `eval-cwpv-test` | Week 8 one-shot held-out test |
| `evaluate-domain-transfer` | Score phone clips with CWPV models |
| `screen-ergonomics` | Screening duration/frequency indicators |
| `detect-zone-events` | Demo polygon entry/exit events |
| `build-week6-report` / `build-week8-report` | End-to-end / final package reports |

## Testing

```powershell
pytest tests/ -v
```

## Project layout

```
Project/
├── configs/                 # sources, taxonomy, pose, ablations, freeze
├── docs/                    # scope, schema, manuscript_draft.md
├── src/worker_activity/     # data, pose, features, models, ergonomics, zones
├── tests/
├── TASKS_WEEK*.md           # weekly trackers
├── data/manifests/          # generated (gitignored)
├── data/processed/          # pose/features (gitignored)
└── reports/                 # generated reports (gitignored)
```

## Documentation

- [Research scope](docs/RESEARCH_SCOPE.md)
- [Manuscript draft](docs/manuscript_draft.md)
- [Data acquisition](docs/DATA_ACQUISITION.md)
- [Data schema](docs/DATA_SCHEMA.md)
- [Joint mapping](docs/joint_mapping.md)
- [Week 4](TASKS_WEEK4.md) · [Week 5](TASKS_WEEK5.md) · [Week 6](TASKS_WEEK6.md) · [Week 7](TASKS_WEEK7.md) · [Week 8](TASKS_WEEK8.md)

## Limitations

- Outputs are **research prototypes**, not certified safety or ergonomic assessments.
- Taxonomy mappings are **provisional**.
- Large phone domain gap — do not over-claim cross-device generalization.
- Zone polygons are **demo configs**, not surveyed site geometry.
- CMA comparison was **out of scope** for this phase.

## License

Project code: MIT. Dataset licenses vary — see `configs/data_sources.yaml`.
