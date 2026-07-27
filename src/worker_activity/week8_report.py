"""Week 8 final research package report."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from worker_activity.config import find_repo_root, resolve_paths_config
from worker_activity.reporting.markdown import bullet_list, dataframe_to_markdown, write_markdown_report


@dataclass
class Week8ReportResult:
    report_path: Path
    warnings: list[str] = field(default_factory=list)


def build_week8_report() -> Week8ReportResult:
    root = find_repo_root()
    paths = resolve_paths_config(repo_root=root)
    warnings: list[str] = []

    artifact_checks = {
        "CWPV train/val features": paths.processed_dir / "cwpv" / "features_train_val.parquet",
        "CWPV test features": paths.processed_dir / "cwpv" / "features_test.parquet",
        "Frozen RF model": root / "outputs" / "models" / "cwpv_baseline_random_forest.joblib",
        "Model meta": root / "outputs" / "models" / "cwpv_baseline_meta.yaml",
        "Week 7 ablations": paths.reports_dir / "week7_ablations.md",
        "Week 7 errors": paths.reports_dir / "week7_error_analysis.md",
        "Held-out test": paths.reports_dir / "cwpv_heldout_test.md",
        "Domain transfer": paths.reports_dir / "domain_transfer_smartphone.md",
        "Week 6 E2E": paths.reports_dir / "week6_end_to_end.md",
        "Manuscript draft": root / "docs" / "manuscript_draft.md",
    }
    presence_rows = []
    for name, path in artifact_checks.items():
        ok = path.is_file()
        if not ok:
            warnings.append(f"Missing artifact: {name} ({path})")
        presence_rows.append({"artifact": name, "present": ok, "path": str(path)})

    meta_snip = "_No model meta._"
    meta_path = root / "outputs" / "models" / "cwpv_baseline_meta.yaml"
    if meta_path.is_file():
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        vm = meta.get("validation_metrics") or {}
        meta_snip = dataframe_to_markdown(
            pd.DataFrame(
                [
                    {
                        "model": k,
                        "val_accuracy": v.get("accuracy"),
                        "val_macro_f1": v.get("macro_f1"),
                    }
                    for k, v in vm.items()
                ]
            )
        )

    heldout = paths.reports_dir / "cwpv_heldout_test.md"
    heldout_body = heldout.read_text(encoding="utf-8") if heldout.is_file() else "_Run eval-cwpv-test._"

    ablation_csv = root / "data" / "processed" / "week7" / "ablation_metrics.csv"
    ablation_table = (
        dataframe_to_markdown(pd.read_csv(ablation_csv))
        if ablation_csv.is_file()
        else "_Run run-cwpv-ablations._"
    )

    report_path = paths.reports_dir / "week8_final_package.md"
    write_markdown_report(
        report_path,
        "Week 8 Final Research Package",
        {
            "Project status": (
                "Weeks 2–8 research software package for vision-based construction worker "
                "activity recognition and screening-level ergonomic / zone indicators.\n\n"
                "Three workstreams remain separate: **A activity**, **B ergonomics**, **C zones**."
            ),
            "Artifact checklist": dataframe_to_markdown(pd.DataFrame(presence_rows)),
            "Frozen validation metrics (from model meta)": meta_snip,
            "Week 7 ablation metrics": ablation_table,
            "Held-out test report (excerpt)": heldout_body[:3500],
            "Reproducibility commands": (
                "```powershell\n"
                "$env:RULA_DATA_ROOT = \"C:\\Users\\asahi\\Datasets\\RULA\"\n"
                "python -m worker_activity train-cwpv-baseline\n"
                "python -m worker_activity run-cwpv-ablations\n"
                "python -m worker_activity analyze-cwpv-errors\n"
                "python -m worker_activity extract-cwpv-features --splits test --view camera_1\n"
                "python -m worker_activity eval-cwpv-test\n"
                "python -m worker_activity evaluate-domain-transfer\n"
                "python -m worker_activity build-week6-report --skip-pipelines\n"
                "python -m worker_activity build-week8-report\n"
                "pytest tests/ -q\n"
                "```"
            ),
            "Ethics / limitations": bullet_list(
                [
                    "Outputs are research prototypes — not certified safety or medical assessments.",
                    "CWPV test used only for one-shot final evaluation after freeze.",
                    "Smartphone domain transfer shows large accuracy drop; do not over-claim generalization.",
                    "Zone polygons are demo configs, not surveyed jobsite geometry.",
                    "CMA comparison deferred (dataset not acquired).",
                ]
            ),
            "Warnings": bullet_list(warnings or ["All key artifacts present."]),
            "Generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        },
    )
    return Week8ReportResult(report_path=report_path, warnings=warnings)
