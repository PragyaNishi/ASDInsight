"""Exploratory facial affect dynamics (explicitly excluded from screening risk scores)."""

from __future__ import annotations

from collections.abc import Sequence

from asdinsight.config import FeatureConfig
from asdinsight.features.common import landmark_distance_2d, safe_range, safe_variance
from asdinsight.schemas import FrameLandmarks

# Canonical FaceMesh landmarks for expression dynamics normalized by inter-ocular distance.
_RIGHT_EYE_OUTER = 33
_LEFT_EYE_OUTER = 263
_MOUTH_LEFT = 291
_MOUTH_RIGHT = 61
_UPPER_LIP = 13
_LOWER_LIP = 14
_RIGHT_EYE_TOP = 159
_RIGHT_EYE_BOTTOM = 145
_LEFT_EYE_TOP = 386
_LEFT_EYE_BOTTOM = 374
_RIGHT_BROW = 55
_LEFT_BROW = 285


def _extract_frame_expression_proxies(frame: FrameLandmarks) -> dict[str, float] | None:
    """Extract scale-invariant FaceMesh expression ratios (plus blendshapes if available)."""
    face = frame.face_landmarks
    if len(face) <= max(_MOUTH_LEFT, _LEFT_EYE_BOTTOM):
        return None

    iod = landmark_distance_2d(face[_RIGHT_EYE_OUTER], face[_LEFT_EYE_OUTER])
    if iod < 1e-6:
        return None

    mouth_open = landmark_distance_2d(face[_UPPER_LIP], face[_LOWER_LIP]) / iod
    mouth_width = landmark_distance_2d(face[_MOUTH_RIGHT], face[_MOUTH_LEFT]) / iod
    right_eye_open = landmark_distance_2d(face[_RIGHT_EYE_TOP], face[_RIGHT_EYE_BOTTOM]) / iod
    left_eye_open = landmark_distance_2d(face[_LEFT_EYE_TOP], face[_LEFT_EYE_BOTTOM]) / iod
    eye_aperture = 0.5 * (right_eye_open + left_eye_open)
    right_brow_lift = abs(face[_RIGHT_BROW].y - face[_RIGHT_EYE_TOP].y) / iod
    left_brow_lift = abs(face[_LEFT_BROW].y - face[_LEFT_EYE_TOP].y) / iod
    brow_elevation = 0.5 * (right_brow_lift + left_brow_lift)

    proxies = {
        "mouth_aspect_ratio": float(mouth_open),
        "mouth_width_ratio": float(mouth_width),
        "eye_aperture_ratio": float(eye_aperture),
        "brow_elevation_ratio": float(brow_elevation),
    }

    # Include pre-populated blendshapes if provided by downstream Tasks backend.
    for key in ("mouthSmileLeft", "mouthSmileRight", "browInnerUp", "jawOpen"):
        if key in frame.facial_blendshapes:
            proxies[f"blendshape_{key}"] = float(frame.facial_blendshapes[key])

    return proxies


def extract_exploratory_facial_affect(
    frames: Sequence[FrameLandmarks],
    config: FeatureConfig,
) -> dict[str, float | None]:
    """Compute exploratory range and variance of FaceMesh expression features over time."""
    if not config.include_exploratory_facial_affect or not frames:
        return {
            "exploratory_only": 1.0,
            "mouth_aspect_range": None,
            "mouth_aspect_variance": None,
            "mouth_width_range": None,
            "mouth_width_variance": None,
            "eye_aperture_range": None,
            "eye_aperture_variance": None,
            "brow_elevation_range": None,
            "brow_elevation_variance": None,
            "valid_affect_frame_ratio": 0.0,
        }

    series: dict[str, list[float]] = {
        "mouth_aspect_ratio": [],
        "mouth_width_ratio": [],
        "eye_aperture_ratio": [],
        "brow_elevation_ratio": [],
    }
    valid_count = 0

    for frame in frames:
        proxies = _extract_frame_expression_proxies(frame)
        if proxies is None:
            continue
        valid_count += 1
        for key, val in proxies.items():
            series.setdefault(key, []).append(val)

    valid_ratio = valid_count / float(len(frames))
    result: dict[str, float | None] = {
        "exploratory_only": 1.0,
        "mouth_aspect_range": safe_range(series["mouth_aspect_ratio"]),
        "mouth_aspect_variance": safe_variance(series["mouth_aspect_ratio"]),
        "mouth_width_range": safe_range(series["mouth_width_ratio"]),
        "mouth_width_variance": safe_variance(series["mouth_width_ratio"]),
        "eye_aperture_range": safe_range(series["eye_aperture_ratio"]),
        "eye_aperture_variance": safe_variance(series["eye_aperture_ratio"]),
        "brow_elevation_range": safe_range(series["brow_elevation_ratio"]),
        "brow_elevation_variance": safe_variance(series["brow_elevation_ratio"]),
        "valid_affect_frame_ratio": float(valid_ratio),
    }

    for bs_key in ("blendshape_mouthSmileLeft", "blendshape_mouthSmileRight", "blendshape_browInnerUp", "blendshape_jawOpen"):
        if bs_key in series and series[bs_key]:
            result[f"{bs_key}_range"] = safe_range(series[bs_key])
            result[f"{bs_key}_variance"] = safe_variance(series[bs_key])

    return result
