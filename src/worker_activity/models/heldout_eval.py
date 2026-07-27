"""Week 8 one-shot held-out CWPV test evaluation (frozen protocol)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from worker_activity.config import find_repo_root, load_yaml, resolve_paths_config
from worker_activity.models.baseline_classifier import (
    _feature_columns,
    _prepare_xy,
    load_cwpv_baseline_artifacts,
)
from worker_activity.reporting.markdown import bullet_list, dataframe_to_markdown, write_markdown_report


@dataclass
class HeldOutTestResult:
    metrics: dict[str, dict[str, float]]
    report_path: Path
    predictions_path: Path
    warnings: list[str] = field(default_factory=list)


def load_freeze_config(path: Path | None = None) -> dict[str, Any]:
    root = find_repo_root()
    cfg_path = path or root / "configs" / "experiment_freeze_week7.yaml"
    return load_yaml(cfg_path)


def eval_cwpv_test(
    *,
    features_path: Path | None = None,
    freeze_config_path: Path | None = None,
    model_dir: Path | None = None,
) -> HeldOutTestResult:
    """Score frozen CWPV models on the held-out test feature file (no training)."""
    root = find_repo_root()
    paths = resolve_paths_config(repo_root=root)
    freeze = load_freeze_config(freeze_config_path)

    data_cfg = freeze.get("data", {})
    feat_rel = data_cfg.get("test_features", "data/processed/cwpv/features_test.parquet")
    feat_path = features_path or (root / feat_rel)
    if not feat_path.is_file():
        raise FileNotFoundError(
            f"Test features not found: {feat_path}. "
            "Run: python -m worker_activity extract-cwpv-features --splits test --view camera_1"
        )

    df = pd.read_parquet(feat_path)
    if "split" in df.columns and not (df["split"] == "test").all():
        # Allow files that only contain test rows without forcing the column,
        # but reject accidental train/val contamination.
        bad = df[df["split"].astype(str) != "test"]
        if not bad.empty:
            raise ValueError(
                f"Test feature file contains non-test rows ({len(bad)}). Refusing to evaluate."
            )

    models, meta = load_cwpv_baseline_artifacts(model_dir=model_dir)
    label_column = str(
        freeze.get("label_column")
        or meta.get("label_column")
        or "canonical_activity"
    )
    feature_cols: list[str] = list(meta.get("feature_columns") or [])
    if not feature_cols:
        feature_cols = _feature_columns(df)

    missing = [c for c in feature_cols if c not in df.columns]
    for col in missing:
        df[col] = 0.0

    x, y_true, usable = _prepare_xy(df, label_column=label_column, feature_cols=feature_cols)
    if usable.empty:
        raise ValueError(f"No labeled test rows in {feat_path}")

    preferred = str(freeze.get("model", {}).get("name", "random_forest"))
    model_names = [preferred] if preferred in models else list(models.keys())

    metrics: dict[str, dict[str, float]] = {}
    pred_frames: list[pd.DataFrame] = []
    reports: dict[str, str] = {}
    for name in model_names:
        model = models[name]
        y_pred = model.predict(x)
        metrics[name] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }
        reports[name] = classification_report(y_true, y_pred, zero_division=0)
        pred_df = usable[
            [
                c
                for c in ["relative_path", "file_name", "subject_id", "logical_sample_id", label_column]
                if c in usable.columns
            ]
        ].copy()
        pred_df["model"] = name
        pred_df["predicted"] = y_pred
        pred_df["correct"] = pred_df["predicted"].astype(str) == pred_df[label_column].astype(str)
        pred_frames.append(pred_df)

    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = paths.reports_dir / "cwpv_test_predictions.csv"
    report_path = paths.reports_dir / "cwpv_heldout_test.md"
    if pred_frames:
        pd.concat(pred_frames, ignore_index=True).to_csv(predictions_path, index=False)
    else:
        pd.DataFrame().to_csv(predictions_path, index=False)

    warnings = [
        "ONE-SHOT held-out evaluation: no training or hyperparameter tuning on test.",
        f"Freeze protocol: {freeze.get('protocol_name', 'week7_freeze')}",
        f"Filled {len(missing)} missing feature columns with 0.0." if missing else "Feature columns aligned with training meta.",
    ]
    val_metrics = meta.get("validation_metrics") or {}

    lines = [
        "# CWPV Held-Out Test Evaluation (Week 8)",
        "",
        f"_Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}_",
        "",
        "**Policy:** Frozen Week 7 model scored once on the subject-disjoint test split.",
        "",
        f"- Test videos: {len(usable)}",
        f"- Features: {len(feature_cols)}",
        f"- Preferred model: `{preferred}`",
        "",
        "## Test metrics",
        "",
        "| Model | Test Accuracy | Test Macro F1 | Val Accuracy (ref) | Val Macro F1 (ref) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, m in metrics.items():
        vm = val_metrics.get(name) or {}
        lines.append(
            f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
            f"{vm.get('accuracy', float('nan')):.4f} | {vm.get('macro_f1', float('nan')):.4f} |"
        )
    for name, text in reports.items():
        lines.extend(["", f"## Classification report (`{name}`)", "", "```", text.rstrip(), "```"])
    lines.extend(["", "## Warnings", ""])
    for w in warnings:
        lines.append(f"- {w}")
    report_path.write_text("\n".join(lines), encoding="utf-8")

    return HeldOutTestResult(
        metrics=metrics,
        report_path=report_path,
        predictions_path=predictions_path,
        warnings=warnings,
    )
