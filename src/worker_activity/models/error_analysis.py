"""Week 7 validation error analysis for CWPV baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from worker_activity.config import find_repo_root, resolve_paths_config
from worker_activity.reporting.markdown import bullet_list, dataframe_to_markdown, write_markdown_report


@dataclass
class ErrorAnalysisResult:
    report_path: Path
    warnings: list[str] = field(default_factory=list)


def analyze_cwpv_errors(
    *,
    predictions_path: Path | None = None,
    model_filter: str = "random_forest",
) -> ErrorAnalysisResult:
    """Summarize validation prediction errors by class and subject."""
    root = find_repo_root()
    paths = resolve_paths_config(repo_root=root)
    pred_path = predictions_path or paths.reports_dir / "cwpv_baseline_val_predictions.csv"
    warnings: list[str] = [
        "Analysis uses validation predictions only; CWPV test was not used.",
    ]

    if not pred_path.is_file():
        raise FileNotFoundError(
            f"Predictions not found: {pred_path}. Run train-cwpv-baseline first."
        )

    df = pd.read_csv(pred_path)
    label_col = "canonical_activity"
    if label_col not in df.columns:
        raise ValueError(f"Predictions missing `{label_col}` column.")
    if "predicted" not in df.columns:
        raise ValueError("Predictions missing `predicted` column.")

    if "model" in df.columns and model_filter:
        subset = df[df["model"] == model_filter].copy()
        if subset.empty:
            subset = df.copy()
            warnings.append(f"No rows for model={model_filter}; using all models.")
    else:
        subset = df.copy()

    subset["correct"] = subset["predicted"].astype(str) == subset[label_col].astype(str)
    overall_acc = float(subset["correct"].mean()) if len(subset) else float("nan")

    by_class = (
        subset.groupby(label_col)
        .agg(n=("correct", "size"), accuracy=("correct", "mean"))
        .reset_index()
        .sort_values("accuracy")
    )
    by_class["accuracy"] = by_class["accuracy"].map(lambda x: round(float(x), 4))

    by_subject = pd.DataFrame()
    if "subject_id" in subset.columns:
        by_subject = (
            subset.groupby("subject_id")
            .agg(n=("correct", "size"), accuracy=("correct", "mean"))
            .reset_index()
            .sort_values("accuracy")
        )
        by_subject["accuracy"] = by_subject["accuracy"].map(lambda x: round(float(x), 4))

    labels = sorted(set(subset[label_col].astype(str)) | set(subset["predicted"].astype(str)))
    cm = confusion_matrix(
        subset[label_col].astype(str),
        subset["predicted"].astype(str),
        labels=labels,
    )
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.index.name = "true \\ pred"

    errors = subset[~subset["correct"]].copy()
    error_preview = errors.head(25)
    preview_cols = [
        c
        for c in ["relative_path", "subject_id", label_col, "predicted", "model"]
        if c in error_preview.columns
    ]

    report_path = paths.reports_dir / "week7_error_analysis.md"
    write_markdown_report(
        report_path,
        "Week 7 CWPV Validation Error Analysis",
        {
            "Summary": (
                f"Model filter: `{model_filter}`  \n"
                f"Rows: **{len(subset)}**  \n"
                f"Accuracy: **{overall_acc:.4f}**  \n"
                f"Errors: **{int((~subset['correct']).sum())}**"
            ),
            "Per-class accuracy": dataframe_to_markdown(by_class),
            "Per-subject accuracy": (
                dataframe_to_markdown(by_subject) if not by_subject.empty else "_No subject_id column._"
            ),
            "Confusion matrix": dataframe_to_markdown(cm_df.reset_index()),
            "Error preview": (
                dataframe_to_markdown(error_preview[preview_cols])
                if not error_preview.empty and preview_cols
                else "_No errors._"
            ),
            "Notes": bullet_list(
                warnings
                + [
                    f"Source: `{pred_path}`",
                    f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
                ]
            ),
        },
    )
    return ErrorAnalysisResult(report_path=report_path, warnings=warnings)
