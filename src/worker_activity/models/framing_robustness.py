"""Compare the Week 4 features with body-centred ones when only the filming changes.

Every clip from the CWPV train and validation splits is scored by a model that never
saw that participant. Each clip is scored as recorded, then again after its skeleton is
re-framed or trimmed. The test split and the phone clips are never read here.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from worker_activity.config import find_repo_root, resolve_paths_config
from worker_activity.features.body_centered_features import body_centered_clip_features
from worker_activity.features.pose_skeleton_features import extract_video_pose_features
from worker_activity.reporting.markdown import dataframe_to_markdown, write_markdown_report

CWPV_WIDTH, CWPV_HEIGHT, CWPV_FPS = 640.0, 480.0, 30.0
FRAME_STRIDE = 2
PHONE_ASPECT = 478 / 850
SHORT_CLIP_SECONDS = 4.0
N_FOLDS = 6
SEED = 42
NO_POSE = "no_usable_pose"


@dataclass
class Clip:
    pose: pd.DataFrame
    width: float = CWPV_WIDTH
    height: float = CWPV_HEIGHT


def as_recorded(clip: Clip, rng: np.random.Generator) -> Clip:
    return clip


def portrait(clip: Clip, rng: np.random.Generator) -> Clip:
    """Same scene and pixels, cut to a phone-shaped upright frame around the worker."""
    pose, width = clip.pose.copy(), clip.height * PHONE_ASPECT
    hips = pose["landmark"].isin(["LEFT_HIP", "RIGHT_HIP"])
    centre = pose.loc[hips, "x"].median() * clip.width
    pose["x"] = (pose["x"] * clip.width - centre + width / 2) / width
    pose["z"] *= clip.width / width
    return Clip(pose, width, clip.height)


def reframed(clip: Clip, rng: np.random.Generator) -> Clip:
    """Camera 1.2 to 1.8 times closer and aimed up to 15% of the frame away."""
    pose = clip.pose.copy()
    zoom = rng.uniform(1.2, 1.8)
    shift_x, shift_y = rng.uniform(-0.15, 0.15, 2)
    pose["x"] = 0.5 + (pose["x"] - 0.5) * zoom + shift_x
    pose["y"] = 0.5 + (pose["y"] - 0.5) * zoom + shift_y
    pose["z"] *= zoom
    return Clip(pose, clip.width, clip.height)


def short(clip: Clip, rng: np.random.Generator) -> Clip:
    """Only the middle four seconds."""
    frames = clip.pose["frame_index"]
    half = SHORT_CLIP_SECONDS * CWPV_FPS / FRAME_STRIDE / 2
    middle = (frames.min() + frames.max()) / 2
    keep = (frames >= middle - half) & (frames < middle + half)
    return Clip(clip.pose[keep], clip.width, clip.height)


CONDITIONS: dict[str, Callable[[Clip, np.random.Generator], Clip]] = {
    "as recorded": as_recorded,
    "portrait frame": portrait,
    "closer and off-centre": reframed,
    "middle 4 seconds": short,
}


def original_features(clip: Clip) -> dict[str, float]:
    return extract_video_pose_features(clip.pose)


def body_features(clip: Clip) -> dict[str, float]:
    return body_centered_clip_features(
        clip.pose,
        width=clip.width,
        height=clip.height,
        fps=CWPV_FPS,
        frame_stride=FRAME_STRIDE,
    )


FEATURE_SETS = {"original": original_features, "body-centred": body_features}


def _clip_rows(args: tuple[int, str]) -> list[tuple[int, str, str, dict[str, float]]]:
    number, pose_path = args
    clip = Clip(pd.read_parquet(pose_path))
    rows = []
    for condition, change in CONDITIONS.items():
        changed = change(clip, np.random.default_rng([SEED, number]))
        for name, extract in FEATURE_SETS.items():
            rows.append((number, condition, name, extract(changed)))
    return rows


def cross_validate(
    tables: dict[str, pd.DataFrame], labels: np.ndarray, people: np.ndarray
) -> dict[str, np.ndarray]:
    """Train on clips as recorded; predict each condition for participants left out."""
    base = tables["as recorded"]
    unique = np.unique(people)
    predictions = {c: np.full(len(labels), NO_POSE, dtype=object) for c in tables}
    for held_out in (unique[i::N_FOLDS] for i in range(min(N_FOLDS, len(unique)))):
        test = np.isin(people, held_out)
        train = ~test & base.notna().any(axis=1).to_numpy()
        medians = base[train].median()
        model = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
        model.fit(base[train].fillna(medians).fillna(0.0).to_numpy(), labels[train])
        for condition, table in tables.items():
            usable = test & table.notna().any(axis=1).to_numpy()
            if usable.any():
                filled = table[usable].fillna(medians).fillna(0.0).to_numpy()
                predictions[condition][usable] = model.predict(filled)
    return predictions


def evaluate_framing_robustness() -> tuple[pd.DataFrame, Path]:
    root = find_repo_root()
    paths = resolve_paths_config(repo_root=root)
    listing = pd.read_parquet(
        paths.processed_dir / "cwpv" / "features_train_val.parquet",
        columns=["file_name", "canonical_activity", "subject_id", "split"],
    ).reset_index(drop=True)
    if not set(listing["split"]) <= {"train", "validation"}:
        raise ValueError("Only train and validation clips may be used here.")
    pose_dir = paths.processed_dir / "cwpv" / "pose"
    jobs = [
        (i, str(pose_dir / f"{Path(name).stem}_pose.parquet"))
        for i, name in enumerate(listing["file_name"])
    ]
    with ProcessPoolExecutor() as pool:
        rows = [row for clip in pool.map(_clip_rows, jobs, chunksize=8) for row in clip]

    labels = listing["canonical_activity"].astype(str).to_numpy()
    people = listing["subject_id"].to_numpy()
    results = []
    for name in FEATURE_SETS:
        tables = {
            condition: pd.DataFrame(
                [r[3] for r in rows if r[1] == condition and r[2] == name]
            )
            for condition in CONDITIONS
        }
        for condition, predicted in cross_validate(tables, labels, people).items():
            results.append(
                {
                    "features": name,
                    "condition": condition,
                    "clips": len(labels),
                    "accuracy": round(accuracy_score(labels, predicted), 4),
                    "macro_f1": round(
                        f1_score(
                            labels,
                            predicted,
                            labels=np.unique(labels),
                            average="macro",
                            zero_division=0,
                        ),
                        4,
                    ),
                }
            )
    table = pd.DataFrame(results)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    report = paths.reports_dir / "framing_robustness.md"
    write_markdown_report(
        report,
        "Framing robustness: original and body-centred features",
        {
            "Method": (
                f"{len(labels)} CWPV train and validation clips, {N_FOLDS}-fold by "
                "participant, Random Forest trained on clips as recorded. "
                "The test split and phone clips are not used."
            ),
            "Results": dataframe_to_markdown(table),
        },
    )
    return table, report
