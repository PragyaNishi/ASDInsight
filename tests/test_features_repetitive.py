"""Unit tests for repetitive movement spectral, autocorrelation, and energy features."""

from __future__ import annotations

import math

import pytest

from asdinsight.config import FeatureConfig
from asdinsight.features.repetitive_movement import extract_repetitive_movement_indicators
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.schemas import FrameLandmarks, LandmarkPoint


def _make_motion_frame(
    idx: int,
    t: float,
    *,
    lw_xy: tuple[float, float] | None,
    rw_xy: tuple[float, float] | None = (0.3, 0.2),
    head_xy: tuple[float, float] = (0.0, -0.5),
) -> FrameLandmarks:
    joints = {
        "head": LandmarkPoint(x=head_xy[0], y=head_xy[1], visibility=0.95),
        "left_shoulder": LandmarkPoint(x=-0.3, y=-0.3, visibility=0.95),
        "right_shoulder": LandmarkPoint(x=0.3, y=-0.3, visibility=0.95),
        "left_elbow": LandmarkPoint(x=-0.35, y=0.0, visibility=0.95),
        "right_elbow": LandmarkPoint(x=0.35, y=0.0, visibility=0.95),
        "left_wrist": (
            LandmarkPoint(x=lw_xy[0], y=lw_xy[1], visibility=0.95) if lw_xy is not None else None
        ),
        "right_wrist": (
            LandmarkPoint(x=rw_xy[0], y=rw_xy[1], visibility=0.95) if rw_xy is not None else None
        ),
        "left_hip": LandmarkPoint(x=-0.2, y=0.4, visibility=0.95),
        "right_hip": LandmarkPoint(x=0.2, y=0.4, visibility=0.95),
    }
    return FrameLandmarks(
        frame_index=idx,
        timestamp_sec=t,
        subject_detected=True,
        pose_detected=True,
        upper_body=build_upper_body_skeleton(joints),
        normalized=True,
    )


def test_sinusoidal_wrist_oscillation_spectrum_and_autocorr() -> None:
    cfg = FeatureConfig()
    fps = 30.0
    freq_hz = 2.5
    amp = 0.25
    frames = []
    for i in range(120):  # 4.0 seconds -> 10 full cycles
        t = i / fps
        y = amp * math.sin(2.0 * math.pi * freq_hz * t)
        frames.append(_make_motion_frame(i, t, lw_xy=(-0.3, y), rw_xy=(0.3, y)))

    res = extract_repetitive_movement_indicators(frames, cfg)
    assert res["wrist_dominant_freq_hz"] == pytest.approx(2.5, abs=0.25)
    assert res["wrist_spectral_peak_ratio"] is not None
    assert res["wrist_spectral_peak_ratio"] > 0.65
    assert res["wrist_autocorr_period_sec"] == pytest.approx(1.0 / freq_hz, abs=0.04)
    assert res["wrist_autocorr_peak_strength"] is not None
    assert res["wrist_autocorr_peak_strength"] > 0.70

    # Analytical mean squared velocity of A*sin(w*t) is 0.5 * (w * A)^2
    expected_energy = 0.5 * ((2.0 * math.pi * freq_hz * amp) ** 2)
    assert res["wrist_movement_energy"] == pytest.approx(expected_energy, rel=0.15)
    assert res["bilateral_wrist_speed_corr"] is not None
    assert res["bilateral_wrist_speed_corr"] > 0.90


def test_stationary_pose_yields_zero_energy_and_no_false_period() -> None:
    cfg = FeatureConfig()
    frames = [
        _make_motion_frame(i, i / 15.0, lw_xy=(-0.3, 0.2), rw_xy=(0.3, 0.2))
        for i in range(45)
    ]
    res = extract_repetitive_movement_indicators(frames, cfg)
    assert res["wrist_movement_energy"] == pytest.approx(0.0)
    assert res["head_movement_energy"] == pytest.approx(0.0)
    assert res["wrist_autocorr_period_sec"] is None


def test_long_missing_gap_not_bridged_into_fake_velocity() -> None:
    cfg = FeatureConfig(max_consecutive_gap_sec=0.3)
    # Two static segments separated by a 1.0s missing gap where wrist position jumped by 1.0.
    frames = [
        _make_motion_frame(0, 0.0, lw_xy=(-0.5, 0.0), rw_xy=(0.3, 0.2)),
        _make_motion_frame(1, 0.1, lw_xy=(-0.5, 0.0), rw_xy=(0.3, 0.2)),
        _make_motion_frame(2, 0.5, lw_xy=None, rw_xy=None),
        _make_motion_frame(3, 1.1, lw_xy=(0.5, 0.0), rw_xy=(0.3, 0.2)),
        _make_motion_frame(4, 1.2, lw_xy=(0.5, 0.0), rw_xy=(0.3, 0.2)),
    ]
    res = extract_repetitive_movement_indicators(frames, cfg)
    # Within each segment velocity is 0; gap is never bridged!
    assert res["wrist_movement_energy"] == pytest.approx(0.0)
