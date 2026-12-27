"""Body-centred pose features that ignore camera framing and clip length.

The Week 4 features (`pose_skeleton_features`) work on MediaPipe's normalised image
coordinates, so they change with the shape of the video, where the person stands in
the frame, how large they appear and how long the clip is. Here each frame is first
converted to square pixels, centred on the hips and scaled by torso length. Speeds are
per second, and windows are defined in seconds.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

LANDMARKS = (
    "NOSE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
)
_INDEX = {name: i for i, name in enumerate(LANDMARKS)}

DEFAULT_WINDOW_SECONDS = 2.0
DEFAULT_WINDOW_STRIDE_SECONDS = 1.0
MIN_WINDOW_FRAMES = 8
MAX_SPEED_GAP_SECONDS = 0.25


def pose_pixels(
    pose_df: pd.DataFrame, *, width: float, height: float, fps: float, frame_stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (seconds, xy) with xy in square pixels, shape (frames, landmarks, 2).

    Times come from `frame_index`, the position among sampled frames, so frames where
    no person was detected leave a gap instead of being silently closed up.
    """
    if min(width, height, fps, frame_stride) <= 0:
        raise ValueError("width, height, fps and frame_stride must be positive")
    if pose_df.empty:
        return np.empty(0), np.empty((0, len(LANDMARKS), 2))
    wide = pose_df[pose_df["landmark"].isin(LANDMARKS)].pivot(
        index="frame_index", columns="landmark", values=["x", "y"]
    )
    names = list(LANDMARKS)
    x = wide["x"].reindex(columns=names).to_numpy(dtype=float) * width
    y = wide["y"].reindex(columns=names).to_numpy(dtype=float) * height
    seconds = wide.index.to_numpy(dtype=float) * frame_stride / fps
    return seconds, np.stack([x, y], axis=-1)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    u, v = a - b, c - b
    norm = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.sum(u * v, axis=1) / norm
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _from_vertical(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Degrees between the bottom-to-top segment and straight up (0 = upright)."""
    d = top - bottom
    return np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1]))


def frame_signals(seconds: np.ndarray, xy: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame posture and speed signals in torso lengths, degrees and seconds.

    Left/right pairs are stored as the higher and lower of the two sides, so a
    mirrored video gives the same values.
    """
    if len(xy) == 0:
        return {}

    def p(name: str) -> np.ndarray:
        return xy[:, _INDEX[name]]

    hip = (p("LEFT_HIP") + p("RIGHT_HIP")) / 2
    shoulder = (p("LEFT_SHOULDER") + p("RIGHT_SHOULDER")) / 2
    # The torso looks shorter when it points at the camera, so use its typical long value.
    torso = np.nanpercentile(np.linalg.norm(shoulder - hip, axis=1), 75)
    if not np.isfinite(torso) or torso < 1e-6:
        return {}

    signals: dict[str, np.ndarray] = {
        "torso_lean_deg": _from_vertical(shoulder, hip),
        "shoulder_height": (hip - shoulder)[:, 1] / torso,
        "head_height": (hip - p("NOSE"))[:, 1] / torso,
        "wrist_gap": np.linalg.norm(p("LEFT_WRIST") - p("RIGHT_WRIST"), axis=1) / torso,
        "ankle_gap": np.linalg.norm(p("LEFT_ANKLE") - p("RIGHT_ANKLE"), axis=1) / torso,
    }

    def both(name: str, make) -> None:
        pair = np.stack([make("LEFT"), make("RIGHT")])
        signals[f"{name}_high"] = pair.max(axis=0)
        signals[f"{name}_low"] = pair.min(axis=0)

    def joint(a: str, b: str, c: str):
        return lambda s: _angle(p(f"{s}_{a}"), p(f"{s}_{b}"), p(f"{s}_{c}"))

    both("elbow_deg", joint("SHOULDER", "ELBOW", "WRIST"))
    both("shoulder_deg", joint("HIP", "SHOULDER", "ELBOW"))
    both("hip_deg", joint("SHOULDER", "HIP", "KNEE"))
    both("knee_deg", joint("HIP", "KNEE", "ANKLE"))
    both("shin_lean_deg", lambda s: _from_vertical(p(f"{s}_KNEE"), p(f"{s}_ANKLE")))
    both("wrist_above_shoulder", lambda s: (shoulder - p(f"{s}_WRIST"))[:, 1] / torso)
    both("wrist_above_hip", lambda s: (hip - p(f"{s}_WRIST"))[:, 1] / torso)
    both("wrist_reach", lambda s: np.abs((p(f"{s}_WRIST") - hip)[:, 0]) / torso)
    both("hip_above_ankle", lambda s: (p(f"{s}_ANKLE") - hip)[:, 1] / torso)
    both("hip_above_knee", lambda s: (p(f"{s}_KNEE") - hip)[:, 1] / torso)

    dt = np.diff(seconds, prepend=np.nan)
    dt[~(dt <= MAX_SPEED_GAP_SECONDS)] = np.nan

    def speed(points: np.ndarray) -> np.ndarray:
        step = np.diff(points, axis=0, prepend=np.full((1, 2), np.nan))
        return np.linalg.norm(step, axis=1) / torso / dt

    signals["hip_speed"] = speed(hip)
    both("wrist_speed", lambda s: speed(p(f"{s}_WRIST") - hip))
    return signals


def body_centered_windows(
    pose_df: pd.DataFrame,
    *,
    width: float,
    height: float,
    fps: float,
    frame_stride: int,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    window_stride_seconds: float = DEFAULT_WINDOW_STRIDE_SECONDS,
) -> pd.DataFrame:
    """One row of features per time window. Empty when too few frames have a pose.

    Neither clip length, frame count nor window count is a feature. Predict each
    window and average the probabilities to label a clip.
    """
    if window_seconds <= 0 or window_stride_seconds <= 0:
        raise ValueError("window lengths must be positive")
    seconds, xy = pose_pixels(
        pose_df, width=width, height=height, fps=fps, frame_stride=frame_stride
    )
    signals = frame_signals(seconds, xy)
    if not signals:
        return pd.DataFrame()

    last_start = max(seconds[-1] - window_seconds, seconds[0])
    starts = np.arange(seconds[0], last_start + 1e-9, window_stride_seconds)
    rows = []
    for start in starts:
        inside = (seconds >= start) & (seconds < start + window_seconds)
        if inside.sum() < MIN_WINDOW_FRAMES:
            continue
        row: dict[str, float] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
            for name, values in signals.items():
                chunk = values[inside]
                low, mid, high = np.nanpercentile(chunk, [10, 50, 90])
                row[f"{name}_p10"] = low
                row[f"{name}_p50"] = mid
                row[f"{name}_p90"] = high
                row[f"{name}_std"] = np.nanstd(chunk)
        rows.append(row)
    return pd.DataFrame(rows)


def body_centered_clip_features(pose_df: pd.DataFrame, **kwargs) -> dict[str, float]:
    """One feature row per clip: mean and spread of each window feature.

    Returns an empty dict when no window has enough detected frames. Treat that as
    "no usable pose" and do not predict; filling it with zeros invents a posture.
    """
    windows = body_centered_windows(pose_df, **kwargs)
    if windows.empty:
        return {}
    return {
        **windows.mean().add_suffix("_window_mean").to_dict(),
        **windows.std(ddof=0).add_suffix("_window_std").to_dict(),
    }
