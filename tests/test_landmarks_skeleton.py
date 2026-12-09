"""Unit tests for upper-body skeleton harmonization across MediaPipe, OpenPose, and Kinect."""

from __future__ import annotations

import pytest

from asdinsight.landmarks.skeleton import (
    UPPER_BODY_JOINT_NAMES,
    harmonize_upper_body,
)
from asdinsight.schemas import LandmarkPoint


def _make_blank_points(count: int) -> list[LandmarkPoint]:
    return [LandmarkPoint(x=0.0, y=0.0, z=0.0, visibility=0.0) for _ in range(count)]


def test_mediapipe_pose_upper_body_harmonization() -> None:
    pts = _make_blank_points(33)
    pts[0] = LandmarkPoint(x=0.50, y=0.20, z=0.0, visibility=0.95)   # head (nose)
    pts[11] = LandmarkPoint(x=0.60, y=0.40, z=0.0, visibility=0.92)  # left_shoulder
    pts[12] = LandmarkPoint(x=0.40, y=0.40, z=0.0, visibility=0.92)  # right_shoulder
    pts[13] = LandmarkPoint(x=0.65, y=0.55, z=0.0, visibility=0.88)  # left_elbow
    pts[14] = LandmarkPoint(x=0.35, y=0.55, z=0.0, visibility=0.88)  # right_elbow
    pts[15] = LandmarkPoint(x=0.70, y=0.70, z=0.0, visibility=0.85)  # left_wrist
    pts[16] = LandmarkPoint(x=0.30, y=0.70, z=0.0, visibility=0.85)  # right_wrist
    pts[23] = LandmarkPoint(x=0.58, y=0.80, z=0.0, visibility=0.90)  # left_hip
    pts[24] = LandmarkPoint(x=0.42, y=0.80, z=0.0, visibility=0.90)  # right_hip

    skel = harmonize_upper_body(pts, source_format="mediapipe_pose", min_visibility=0.5)
    assert set(skel.joints.keys()) == set(UPPER_BODY_JOINT_NAMES)
    assert skel.valid_joint_ratio == pytest.approx(1.0)
    assert skel.torso_center is not None
    assert skel.torso_center.x == pytest.approx(0.50)
    assert skel.torso_center.y == pytest.approx(0.60)
    assert skel.torso_length == pytest.approx(0.40)


def test_low_visibility_filtered_and_head_fallback() -> None:
    pts = _make_blank_points(33)
    # Nose visibility too low, but left/right eyes are visible -> head fallback midpoint.
    pts[0] = LandmarkPoint(x=0.90, y=0.90, z=0.0, visibility=0.10)
    pts[2] = LandmarkPoint(x=0.52, y=0.20, z=0.0, visibility=0.90)
    pts[5] = LandmarkPoint(x=0.48, y=0.20, z=0.0, visibility=0.90)
    pts[11] = LandmarkPoint(x=0.60, y=0.40, z=0.0, visibility=0.90)
    pts[12] = LandmarkPoint(x=0.40, y=0.40, z=0.0, visibility=0.90)
    pts[15] = LandmarkPoint(x=0.70, y=0.60, z=0.0, visibility=0.20)  # occluded wrist

    skel = harmonize_upper_body(pts, source_format="mediapipe_pose", min_visibility=0.5)
    assert skel.joints["head"] is not None
    assert skel.joints["head"].x == pytest.approx(0.50)
    assert skel.joints["left_wrist"] is None
    # Hips missing -> shoulder-width fallback torso_length
    assert skel.torso_length == pytest.approx(0.20)


def test_openpose_and_kinect_harmonization_interoperability() -> None:
    openpose_pts = _make_blank_points(25)
    openpose_pts[0] = LandmarkPoint(x=0.5, y=0.2, visibility=0.9)
    openpose_pts[5] = LandmarkPoint(x=0.6, y=0.4, visibility=0.9)
    openpose_pts[2] = LandmarkPoint(x=0.4, y=0.4, visibility=0.9)
    openpose_pts[12] = LandmarkPoint(x=0.55, y=0.8, visibility=0.9)
    openpose_pts[9] = LandmarkPoint(x=0.45, y=0.8, visibility=0.9)

    op_skel = harmonize_upper_body(openpose_pts, source_format="openpose_body25", min_visibility=0.5)
    assert op_skel.source_format == "openpose_body25"
    assert op_skel.torso_length == pytest.approx(0.4)

    kinect_pts = _make_blank_points(25)
    kinect_pts[3] = LandmarkPoint(x=0.5, y=0.2, visibility=0.9)
    kinect_pts[4] = LandmarkPoint(x=0.6, y=0.4, visibility=0.9)
    kinect_pts[8] = LandmarkPoint(x=0.4, y=0.4, visibility=0.9)
    kinect_pts[12] = LandmarkPoint(x=0.55, y=0.8, visibility=0.9)
    kinect_pts[16] = LandmarkPoint(x=0.45, y=0.8, visibility=0.9)

    k_skel = harmonize_upper_body(kinect_pts, source_format="kinect_v2", min_visibility=0.5)
    assert k_skel.source_format == "kinect_v2"
    assert k_skel.torso_length == pytest.approx(0.4)
