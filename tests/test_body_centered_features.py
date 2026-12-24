import numpy as np
import pandas as pd
import pytest

from worker_activity.features.body_centered_features import (
    LANDMARKS,
    _angle,
    body_centered_clip_features,
    body_centered_windows,
    frame_signals,
    pose_pixels,
)
from worker_activity.models.framing_robustness import (
    NO_POSE,
    Clip,
    cross_validate,
    portrait,
    reframed,
)


def _pose(n_frames: int = 90, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.7, (len(LANDMARKS), 2))
    base[1:3, 1], base[7:9, 1] = 0.3, 0.6
    rows = []
    for t in range(n_frames):
        for name, (x, y) in zip(LANDMARKS, base + 0.02 * np.sin(t / 5 + base * 9)):
            rows.append({"frame_index": t, "landmark": name, "x": x, "y": y, "z": 0.0})
    return pd.DataFrame(rows)


def _features(clip: Clip, fps: float = 30.0) -> dict[str, float]:
    return body_centered_clip_features(
        clip.pose, width=clip.width, height=clip.height, fps=fps, frame_stride=2
    )


@pytest.mark.parametrize("change", [portrait, reframed])
def test_framing_does_not_change_features(change):
    clip = Clip(_pose())
    before, after = _features(clip), _features(change(clip, np.random.default_rng(1)))
    assert before.keys() == after.keys()
    np.testing.assert_allclose(list(after.values()), list(before.values()), atol=1e-6)


def test_mirrored_video_gives_same_features():
    clip = Clip(_pose())
    flipped = clip.pose.copy()
    flipped["x"] = 1 - flipped["x"]
    swap = {"LEFT": "RIGHT", "RIGHT": "LEFT"}
    flipped["landmark"] = [
        "_".join([swap.get(p, p) for p in name.split("_")]) for name in flipped["landmark"]
    ]
    np.testing.assert_allclose(
        list(_features(Clip(flipped)).values()), list(_features(clip).values()), atol=1e-6
    )


@pytest.mark.parametrize(("width", "height"), [(1920, 1080), (1080, 1920)])
def test_right_angle_is_90_degrees_in_any_video_shape(width, height):
    xy = {name: (500.0, 500.0) for name in LANDMARKS}
    xy |= {"LEFT_SHOULDER": (400.0, 400.0), "LEFT_WRIST": (600.0, 400.0)}
    xy |= {"LEFT_HIP": (500.0, 700.0), "RIGHT_HIP": (500.0, 700.0)}
    pose = pd.DataFrame(
        [
            {"frame_index": 0, "landmark": n, "x": x / width, "y": y / height}
            for n, (x, y) in xy.items()
        ]
    )
    _, points = pose_pixels(pose, width=width, height=height, fps=30, frame_stride=1)
    elbow = _angle(points[:, 1], points[:, 3], points[:, 5])
    assert elbow[0] == pytest.approx(90.0)


def test_speed_is_per_second_not_per_frame():
    pose = _pose()
    slow = body_centered_windows(pose, width=640, height=480, fps=30, frame_stride=2)
    fast = body_centered_windows(pose, width=640, height=480, fps=60, frame_stride=2)
    ratio = fast["hip_speed_p50"].mean() / slow["hip_speed_p50"].mean()
    assert ratio == pytest.approx(2.0, rel=0.1)


def test_undetected_frames_leave_a_time_gap():
    pose = _pose(60)
    pose = pose[(pose["frame_index"] < 10) | (pose["frame_index"] >= 40)]
    seconds, xy = pose_pixels(pose, width=640, height=480, fps=30, frame_stride=2)
    assert seconds[10] - seconds[9] == pytest.approx(31 * 2 / 30)
    assert np.isnan(frame_signals(seconds, xy)["hip_speed"][10])


def test_too_few_frames_returns_nothing():
    assert _features(Clip(_pose(2))) == {}
    assert _features(Clip(_pose(2).iloc[:0])) == {}


def test_no_length_or_position_features():
    names = _features(Clip(_pose()))
    assert not [n for n in names if "count" in n or "hip_center" in n]


def test_clip_without_pose_is_not_given_an_activity():
    labels = np.array(["a", "b"] * 6)
    people = np.repeat(np.arange(6), 2)
    table = pd.DataFrame({"f": [0.0, 1.0] * 6})
    missing = table.copy()
    missing.loc[0, "f"] = np.nan
    predictions = cross_validate({"as recorded": table, "gap": missing}, labels, people)
    assert predictions["gap"][0] == NO_POSE
    assert (predictions["as recorded"] == labels).all()
