# Construction worker activity recognition from video

This project takes video of a construction worker and predicts what they are doing: carrying, kneeling, lifting or lowering, overhead work, or squatting. It tracks the body with MediaPipe Pose, turns the landmarks into joint-angle and movement features, and classifies each video with a Random Forest.

## Result

| Evaluation | Videos | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Held-out CWPV test, participants never seen in training | 133 | **94.0%** | **0.914** |
| Self-filmed smartphone clips, same approach, no retraining | 10 | **20%** | 0.114 |

The model works on new people filmed in the same setup as its training data. It does not work on ordinary phone video: 20% is what uniform guessing would give with five classes. Ten clips is a small test, and short clips, framing, lighting and a single camera angle may all contribute, so the cause of the drop has not been isolated.

**Since then:** a [follow-up](docs/PHONE_GAP_FOLLOWUP.md) found that the phone clips cut off the head and hands and that the original features depended on framing. New body-centred features keep 96.8% cross-validated accuracy when CWPV skeletons are re-framed, where the original ones fall to 86–87%. The phone test still needs to be refilmed.

[docs/RESULTS.md](docs/RESULTS.md) has the split definition, validation and ablation numbers, limitations and the source of each figure. The raw prediction files are not in the repo; the commands below regenerate them.

## How it works

```
video -> MediaPipe Pose landmarks -> joint angles and movement features -> Random Forest -> activity
                                 \-> posture rules (bending, kneeling, squatting, overhead) -> screening indicators
                                 \-> body centre against a polygon -> zone entry and exit events
```

The three outputs are kept separate. Posture indicators and zone events are rule-based and are never used as activity labels.

## Setup

You need Python 3.10 to 3.12. Commands are for PowerShell.

```powershell
git clone https://github.com/Sherap24/rula-worker-activity.git
cd rula-worker-activity
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -q                    # no dataset needed
```

## Reproduce the 94% result

This needs the [CWPV dataset](https://doi.org/10.6084/m9.figshare.27907818) (about 11.6 GB, CC BY 4.0). Keep it outside the clone and point `RULA_DATA_ROOT` at the folder. The download script needs 7-Zip to extract the archive.

```powershell
$env:RULA_DATA_ROOT = "C:\path\to\datasets\RULA"
python scripts/download_cwpv.py --data-root $env:RULA_DATA_ROOT

python -m worker_activity build-inventory
python -m worker_activity build-cwpv-baseline
python -m worker_activity extract-cwpv-features --view camera_1
python -m worker_activity train-cwpv-baseline
python -m worker_activity extract-cwpv-features --splits test --view camera_1
python -m worker_activity eval-cwpv-test
```

Always pass `--data-root` to the download script. The evaluation report is written to `reports/cwpv_heldout_test.md`. For manual download and folder layout, see [docs/DATA_ACQUISITION.md](docs/DATA_ACQUISITION.md).

## Other commands

Run each with `python -m worker_activity <command>`.

| Command | What it does |
|---|---|
| `run-cwpv-ablations` | Compare feature sets on the validation split |
| `evaluate-framing-robustness` | Compare original and body-centred features on re-framed clips |
| `analyze-cwpv-errors` | Confusion and per-class errors on the validation split |
| `extract-smartphone-features` | Pose features for your own clips in `local_smartphone/` under `RULA_DATA_ROOT` |
| `evaluate-domain-transfer` | Score those clips with the CWPV-trained models |
| `screen-ergonomics` | Posture duration and frequency indicators |
| `detect-zone-events` | Entry and exit events for a demo polygon |
| `build-week6-report`, `build-week8-report` | Combined reports |

The 10 smartphone clips are private and not included. To run that test on your own video, name clips like `squatting_01.mp4`.

## Repository layout

```
configs/             dataset registry, label maps, features, frozen experiment settings
data/                generated manifests and features (gitignored)
docs/                results, manuscript draft, data guides
docs/progress/       weekly work logs
scripts/             CWPV download script
src/worker_activity/ data, pose, features, models, ergonomics, zones
tests/               unit tests
```

## Documentation

- [Results](docs/RESULTS.md)
- [Manuscript draft](docs/manuscript_draft.md)
- [Research scope](docs/RESEARCH_SCOPE.md)
- [Data acquisition](docs/DATA_ACQUISITION.md), [data schema](docs/DATA_SCHEMA.md), [joint mapping](docs/joint_mapping.md)
- [Weekly progress logs](docs/progress/)

## Limitations

- This is a research prototype, not a safety or ergonomic assessment tool.
- Activity labels are a provisional mapping of eight scripted CWPV motions to five classes.
- The reported numbers use one of the four CWPV camera views.
- The zone polygon is a demo, not a surveyed site.

## License

Project code: MIT (see [LICENSE](LICENSE)). Dataset licenses vary; see [configs/data_sources.yaml](configs/data_sources.yaml).
