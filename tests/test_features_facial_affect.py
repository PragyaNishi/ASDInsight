"""Unit tests for exploratory facial affect range and variance indicators."""

from __future__ import annotations

import pytest

from asdinsight.config import FeatureConfig
from asdinsight.features.facial_affect import extract_exploratory_facial_affect
from asdinsight.schemas import FrameLandmarks, LandmarkPoint


def _make_affect_frame(idx: int, mouth_gap: float) -> FrameLandmarks:
    face = [LandmarkPoint(x=0.0, y=0.0) for _ in range(468)]
    face[33] = LandmarkPoint(x=-0.25, y=0.0)
    face[263] = LandmarkPoint(x=0.25, y=0.0)  # IOD = 0.5
    face[61] = LandmarkPoint(x=-0.10, y=0.20)
    face[291] = LandmarkPoint(x=0.10, y=0.20)
    face[13] = LandmarkPoint(x=0.0, y=0.20 - mouth_gap / 2.0)
    face[14] = LandmarkPoint(x=0.0, y=0.20 + mouth_gap / 2.0)
    face[159] = LandmarkPoint(x=-0.15, y=-0.02)
    face[145] = LandmarkPoint(x=-0.15, y=0.02)
    face[386] = LandmarkPoint(x=0.15, y=-0.02)
    face[374] = LandmarkPoint(x=0.15, y=0.02)
    face[55] = LandmarkPoint(x=-0.15, y=-0.08)
    face[285] = LandmarkPoint(x=0.15, y=-0.08)
    return FrameLandmarks(
        frame_index=idx,
        timestamp_sec=idx * 0.1,
        subject_detected=True,
        face_detected=True,
        face_landmarks=face,
    )


def test_exploratory_facial_affect_range_and_variance() -> None:
    cfg = FeatureConfig()
    frames = [_make_affect_frame(0, 0.05), _make_affect_frame(1, 0.15), _make_affect_frame(2, 0.05)]
    res = extract_exploratory_facial_affect(frames, cfg)

    assert res["exploratory_only"] == 1.0
    # mouth_gap / IOD -> [0.1, 0.3, 0.1] => range = 0.2
    assert res["mouth_aspect_range"] == pytest.approx(0.2)
    assert res["mouth_aspect_variance"] is not None and res["mouth_aspect_variance"] > 0.0
    assert res["valid_affect_frame_ratio"] == pytest.approx(1.0)


def test_facial_affect_disabled_or_missing_returns_none() -> None:
    cfg_disabled = FeatureConfig(include_exploratory_facial_affect=False)
    res_off = extract_exploratory_facial_affect([_make_affect_frame(0, 0.1)], cfg_disabled)
    assert res_off["exploratory_only"] == 1.0
    assert res_off["mouth_aspect_range"] is None
