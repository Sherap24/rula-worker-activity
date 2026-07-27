"""Tests for Week 7 feature ablations and Week 8 held-out eval helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from worker_activity.models.ablations import run_cwpv_ablations, select_feature_columns
from worker_activity.models.baseline_classifier import save_cwpv_baseline_artifacts
from worker_activity.models.error_analysis import analyze_cwpv_errors
from worker_activity.models.heldout_eval import eval_cwpv_test
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


def test_select_feature_columns_groups():
    cols = [
        "left_knee_flexion_deg_mean",
        "hip_center_speed_per_frame_mean",
        "head_height_y_mean",
        "left_knee_flexion_deg_mean_window_mean",
        "window_count",
        "landmark_visibility_mean",
    ]
    assert "left_knee_flexion_deg_mean" in select_feature_columns(cols, "angles")
    assert "hip_center_speed_per_frame_mean" in select_feature_columns(cols, "kinematics")
    assert "window_count" not in select_feature_columns(cols, "sequence_only")
    assert "left_knee_flexion_deg_mean_window_mean" in select_feature_columns(cols, "window_only")
    assert len(select_feature_columns(cols, "full")) == len(cols)


def test_run_cwpv_ablations_synthetic(tmp_path: Path, monkeypatch):
    rows = []
    for split, n in [("train", 40), ("validation", 20)]:
        for i in range(n):
            label = ["carrying", "kneeling", "squatting", "lifting_lowering", "overhead_work_reaching"][i % 5]
            rows.append(
                {
                    "split": split,
                    "canonical_activity": label,
                    "relative_path": f"{split}/{i}.avi",
                    "subject_id": str(i % 4),
                    "left_knee_flexion_deg_mean": float(i),
                    "right_knee_flexion_deg_mean": float(i + 1),
                    "hip_center_speed_per_frame_mean": float(i % 3),
                    "head_height_y_mean": 0.2 + (i % 5) * 0.05,
                    "left_knee_flexion_deg_mean_window_mean": float(i),
                    "hip_center_speed_per_frame_mean_window_mean": float(i % 3),
                    "window_count": 3.0,
                    "landmark_visibility_mean": 0.9,
                }
            )
    feat = tmp_path / "features.parquet"
    pd.DataFrame(rows).to_parquet(feat, index=False)

    reports = tmp_path / "reports"
    processed = tmp_path / "processed"
    reports.mkdir()
    processed.mkdir()

    class FakePaths:
        reports_dir = reports
        processed_dir = processed
        manifests_dir = tmp_path
        data_root = None
        repo_root = tmp_path

    monkeypatch.setattr(
        "worker_activity.models.ablations.resolve_paths_config",
        lambda **kwargs: FakePaths(),
    )
    monkeypatch.setattr(
        "worker_activity.models.ablations.find_repo_root",
        lambda: tmp_path,
    )

    # Write minimal ablations config under tmp root
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "cwpv_ablations.yaml").write_text(
        "feature_sets: [full, angles, kinematics]\n"
        "models: [random_forest]\n"
        "random_seed: 0\n"
        "label_column: canonical_activity\n"
        "outputs:\n"
        "  metrics_csv: data/processed/week7/ablation_metrics.csv\n"
        "  report: reports/week7_ablations.md\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "processed" / "week7").mkdir(parents=True)
    (tmp_path / "reports").mkdir(exist_ok=True)

    result = run_cwpv_ablations(features_path=feat, config_path=cfg / "cwpv_ablations.yaml")
    assert not result.metrics.empty
    assert set(result.metrics["feature_set"]) <= {"full", "angles", "kinematics"}
    assert result.report_path.is_file()
    assert result.freeze_report_path.is_file()


def test_analyze_cwpv_errors_synthetic(tmp_path: Path, monkeypatch):
    pred = tmp_path / "preds.csv"
    pd.DataFrame(
        [
            {
                "relative_path": "a.avi",
                "subject_id": "1",
                "canonical_activity": "carrying",
                "predicted": "carrying",
                "model": "random_forest",
            },
            {
                "relative_path": "b.avi",
                "subject_id": "1",
                "canonical_activity": "kneeling",
                "predicted": "squatting",
                "model": "random_forest",
            },
            {
                "relative_path": "c.avi",
                "subject_id": "2",
                "canonical_activity": "squatting",
                "predicted": "squatting",
                "model": "random_forest",
            },
        ]
    ).to_csv(pred, index=False)

    class FakePaths:
        reports_dir = tmp_path

    monkeypatch.setattr(
        "worker_activity.models.error_analysis.resolve_paths_config",
        lambda **kwargs: FakePaths(),
    )
    monkeypatch.setattr(
        "worker_activity.models.error_analysis.find_repo_root",
        lambda: tmp_path,
    )
    result = analyze_cwpv_errors(predictions_path=pred)
    assert result.report_path.is_file()
    text = result.report_path.read_text(encoding="utf-8")
    assert "Confusion matrix" in text


def test_eval_cwpv_test_synthetic(tmp_path: Path, monkeypatch):
    # Train tiny RF and save artifacts
    train = pd.DataFrame(
        [
            {"f1": 0.0, "f2": 1.0, "canonical_activity": "carrying"},
            {"f1": 0.1, "f2": 1.1, "canonical_activity": "carrying"},
            {"f1": 5.0, "f2": 0.0, "canonical_activity": "kneeling"},
            {"f1": 5.1, "f2": 0.1, "canonical_activity": "kneeling"},
        ]
    )
    model = Pipeline([("clf", RandomForestClassifier(n_estimators=10, random_state=0))])
    model.fit(train[["f1", "f2"]], train["canonical_activity"])
    model_dir = tmp_path / "models"
    save_cwpv_baseline_artifacts(
        models={"random_forest": model},
        feature_cols=["f1", "f2"],
        label_column="canonical_activity",
        metrics={"random_forest": {"accuracy": 1.0, "macro_f1": 1.0}},
        model_dir=model_dir,
    )

    test = pd.DataFrame(
        [
            {
                "split": "test",
                "canonical_activity": "carrying",
                "relative_path": "t1.avi",
                "f1": 0.05,
                "f2": 1.05,
            },
            {
                "split": "test",
                "canonical_activity": "kneeling",
                "relative_path": "t2.avi",
                "f1": 5.05,
                "f2": 0.05,
            },
        ]
    )
    feat = tmp_path / "features_test.parquet"
    test.to_parquet(feat, index=False)

    freeze = tmp_path / "freeze.yaml"
    freeze.write_text(
        "protocol_name: test\n"
        "label_column: canonical_activity\n"
        "model:\n  name: random_forest\n"
        "data:\n  test_features: features_test.parquet\n",
        encoding="utf-8",
    )

    class FakePaths:
        reports_dir = tmp_path / "reports"
        processed_dir = tmp_path

    FakePaths.reports_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(
        "worker_activity.models.heldout_eval.resolve_paths_config",
        lambda **kwargs: FakePaths(),
    )
    monkeypatch.setattr(
        "worker_activity.models.heldout_eval.find_repo_root",
        lambda: tmp_path,
    )

    result = eval_cwpv_test(
        features_path=feat,
        freeze_config_path=freeze,
        model_dir=model_dir,
    )
    assert "random_forest" in result.metrics
    assert result.report_path.is_file()
    assert result.predictions_path.is_file()


def test_select_feature_columns_rejects_unknown():
    with pytest.raises(ValueError):
        select_feature_columns(["a"], "nope")
