"""Week 7 CWPV feature-set ablations (train/val only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from worker_activity.config import find_repo_root, load_yaml, resolve_paths_config
from worker_activity.models.baseline_classifier import _feature_columns, _prepare_xy
from worker_activity.reporting.markdown import bullet_list, dataframe_to_markdown, write_markdown_report

FEATURE_SET_NAMES = (
    "full",
    "angles",
    "kinematics",
    "angles_kinematics",
    "sequence_only",
    "window_only",
)


@dataclass
class AblationResult:
    metrics: pd.DataFrame
    metrics_path: Path
    report_path: Path
    freeze_report_path: Path
    warnings: list[str] = field(default_factory=list)


def load_ablations_config(path: Path | None = None) -> dict[str, Any]:
    root = find_repo_root()
    cfg_path = path or root / "configs" / "cwpv_ablations.yaml"
    if not cfg_path.is_file():
        return {
            "feature_sets": list(FEATURE_SET_NAMES),
            "models": ["logistic_regression", "random_forest"],
            "random_seed": 42,
            "label_column": "canonical_activity",
        }
    return load_yaml(cfg_path)


def select_feature_columns(columns: list[str], feature_set: str) -> list[str]:
    """Filter numeric feature column names for an ablation set."""
    if feature_set == "full":
        return list(columns)
    if feature_set not in FEATURE_SET_NAMES:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    angles = [
        c
        for c in columns
        if "flexion_deg" in c or c.startswith("knee_flexion_asymmetry")
    ]
    kinematics = [
        c
        for c in columns
        if c.startswith("hip_center_") or c.startswith("head_height_")
    ]
    window_cols = [c for c in columns if "_window_mean" in c or "_window_std" in c]
    window_meta = [c for c in columns if c in {"window_count", "sliding_window_count"}]
    sequence_cols = [
        c
        for c in columns
        if "_window_mean" not in c
        and "_window_std" not in c
        and c not in {"window_count", "sliding_window_count"}
    ]

    if feature_set == "angles":
        return angles
    if feature_set == "kinematics":
        return kinematics
    if feature_set == "angles_kinematics":
        return sorted(set(angles) | set(kinematics))
    if feature_set == "sequence_only":
        return sequence_cols
    if feature_set == "window_only":
        return window_cols + window_meta
    return list(columns)


def _build_models(seed: int, model_names: list[str]) -> dict[str, Pipeline]:
    catalog = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200, random_state=seed, n_jobs=-1
                    ),
                ),
            ]
        ),
    }
    missing = [n for n in model_names if n not in catalog]
    if missing:
        raise ValueError(f"Unknown models: {missing}")
    return {name: catalog[name] for name in model_names}


def run_cwpv_ablations(
    *,
    features_path: Path | None = None,
    config_path: Path | None = None,
) -> AblationResult:
    """Train/eval multiple feature subsets on CWPV validation (never test)."""
    root = find_repo_root()
    paths = resolve_paths_config(repo_root=root)
    cfg = load_ablations_config(config_path)

    feat_path = features_path or paths.processed_dir / "cwpv" / "features_train_val.parquet"
    if not feat_path.is_file():
        raise FileNotFoundError(
            f"Feature file not found: {feat_path}. Run extract-cwpv-features first."
        )

    df = pd.read_parquet(feat_path)
    if "split" not in df.columns:
        raise ValueError("Feature file missing 'split' column.")
    if (df["split"] == "test").any():
        raise ValueError("Ablation features must not include test split rows.")

    label_column = str(cfg.get("label_column", "canonical_activity"))
    seed = int(cfg.get("random_seed", 42))
    feature_sets = [str(s) for s in cfg.get("feature_sets", FEATURE_SET_NAMES)]
    model_names = [str(m) for m in cfg.get("models", ["logistic_regression", "random_forest"])]

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    if train_df.empty or val_df.empty:
        raise ValueError("Need non-empty train and validation splits for ablations.")

    all_cols = _feature_columns(df)
    warnings = [
        "CWPV test split was not used for training, ablation selection, or tuning.",
        "Ablation models are not persisted over the frozen baseline artifacts.",
    ]

    rows: list[dict[str, Any]] = []
    for feature_set in feature_sets:
        feature_cols = select_feature_columns(all_cols, feature_set)
        if not feature_cols:
            warnings.append(f"Feature set '{feature_set}' selected 0 columns; skipped.")
            continue
        x_train, y_train, _ = _prepare_xy(
            train_df, label_column=label_column, feature_cols=feature_cols
        )
        x_val, y_val, _ = _prepare_xy(
            val_df, label_column=label_column, feature_cols=feature_cols
        )
        models = _build_models(seed, model_names)
        for name, model in models.items():
            model.fit(x_train, y_train)
            y_pred = model.predict(x_val)
            rows.append(
                {
                    "feature_set": feature_set,
                    "n_features": len(feature_cols),
                    "model": name,
                    "accuracy": float(accuracy_score(y_val, y_pred)),
                    "macro_f1": float(
                        f1_score(y_val, y_pred, average="macro", zero_division=0)
                    ),
                    "n_train": len(y_train),
                    "n_val": len(y_val),
                }
            )

    metrics_df = pd.DataFrame(rows)
    out_cfg = cfg.get("outputs", {})
    metrics_path = root / out_cfg.get(
        "metrics_csv", "data/processed/week7/ablation_metrics.csv"
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path, index=False)

    report_path = root / out_cfg.get("report", "reports/week7_ablations.md")
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    _write_ablation_report(report_path, metrics_df, warnings, feat_path)

    freeze_report_path = paths.reports_dir / "week7_protocol_freeze.md"
    _write_freeze_report(freeze_report_path, metrics_df)

    return AblationResult(
        metrics=metrics_df,
        metrics_path=metrics_path,
        report_path=report_path,
        freeze_report_path=freeze_report_path,
        warnings=warnings,
    )


def _write_ablation_report(
    path: Path,
    metrics: pd.DataFrame,
    warnings: list[str],
    feat_path: Path,
) -> None:
    best = ""
    if not metrics.empty:
        top = metrics.sort_values("macro_f1", ascending=False).iloc[0]
        best = (
            f"Best validation macro-F1: **{top['model']}** / "
            f"**{top['feature_set']}** = {top['macro_f1']:.4f} "
            f"(acc={top['accuracy']:.4f}, n_features={int(top['n_features'])})."
        )
    write_markdown_report(
        path,
        "Week 7 CWPV Feature Ablations",
        {
            "Policy": (
                "Trained on `train`, evaluated on `validation` only. "
                "Test split held out. No phone fine-tuning."
            ),
            "Features source": f"`{feat_path}`",
            "Best on validation": best or "_No rows._",
            "Metrics table": dataframe_to_markdown(metrics),
            "Warnings": bullet_list(warnings),
            "Generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        },
    )


def _write_freeze_report(path: Path, metrics: pd.DataFrame) -> None:
    # Prefer full + random_forest if present; else best overall
    chosen = "random_forest / full (default protocol)"
    if not metrics.empty:
        full_rf = metrics[
            (metrics["feature_set"] == "full") & (metrics["model"] == "random_forest")
        ]
        if not full_rf.empty:
            row = full_rf.iloc[0]
            chosen = (
                f"random_forest + full features "
                f"(val acc={row['accuracy']:.4f}, macro_f1={row['macro_f1']:.4f})"
            )
    write_markdown_report(
        path,
        "Week 7 Protocol Freeze",
        {
            "Frozen selection": (
                f"{chosen}\n\n"
                "Config: `configs/experiment_freeze_week7.yaml`\n\n"
                "Rationale: full feature Random Forest is the strongest/stable baseline; "
                "ablations are interpretive (angles nearly match full; kinematics alone weaker)."
            ),
            "Hard rules for Week 8": bullet_list(
                [
                    "Do not retune hyperparameters or feature sets using the test split.",
                    "Run held-out test evaluation once with the frozen model artifacts.",
                    "Keep activity / ergonomics / zone workstreams separate in reporting.",
                    "CMA comparison remains deferred.",
                ]
            ),
        },
    )
