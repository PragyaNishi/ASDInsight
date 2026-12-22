"""Upper-body skeleton harmonization and format mappings (MediaPipe, OpenPose, Kinect)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from asdinsight.schemas import (
    LandmarkPoint,
    SkeletonSourceFormat,
    UpperBodyJointName,
    UpperBodySkeleton,
)

UPPER_BODY_JOINT_NAMES: tuple[UpperBodyJointName, ...] = (
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
)

# Canonical index mappings for cross-dataset harmonization across video & skeleton corpora.
SKELETON_FORMAT_MAPS: dict[SkeletonSourceFormat, dict[UpperBodyJointName, int]] = {
    "mediapipe_pose": {
        "head": 0,  # Nose (falls back to eye/ear midpoint if low visibility)
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_elbow": 13,
        "right_elbow": 14,
        "left_wrist": 15,
        "right_wrist": 16,
        "left_hip": 23,
        "right_hip": 24,
    },
    "openpose_body25": {
        "head": 0,
        "left_shoulder": 5,
        "right_shoulder": 2,
        "left_elbow": 6,
        "right_elbow": 3,
        "left_wrist": 7,
        "right_wrist": 4,
        "left_hip": 12,
        "right_hip": 9,
    },
    "openpose_coco18": {
        "head": 0,
        "left_shoulder": 5,
        "right_shoulder": 2,
        "left_elbow": 6,
        "right_elbow": 3,
        "left_wrist": 7,
        "right_wrist": 4,
        "left_hip": 11,
        "right_hip": 8,
    },
    "romp_smpl24": {
        "head": 15,
        "left_shoulder": 16,
        "right_shoulder": 17,
        "left_elbow": 18,
        "right_elbow": 19,
        "left_wrist": 20,
        "right_wrist": 21,
        "left_hip": 1,
        "right_hip": 2,
    },
    "kinect_v2": {
        "head": 3,
        "left_shoulder": 4,
        "right_shoulder": 8,
        "left_elbow": 5,
        "right_elbow": 9,
        "left_wrist": 6,
        "right_wrist": 10,
        "left_hip": 12,
        "right_hip": 16,
    },
    "canonical": {name: idx for idx, name in enumerate(UPPER_BODY_JOINT_NAMES)},
}

_MEDIAPIPE_HEAD_FALLBACK_INDICES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)


def _is_point_visible(point: LandmarkPoint | None, min_visibility: float) -> bool:
    """Return True if a landmark point exists and passes visibility thresholding."""
    if point is None:
        return False
    if point.visibility is not None and point.visibility < min_visibility:
        return False
    if point.presence is not None and point.presence < min_visibility:
        return False
    return True


def _midpoint(points: Sequence[LandmarkPoint]) -> LandmarkPoint | None:
    """Compute the unweighted 3D centroid of one or more LandmarkPoints."""
    if not points:
        return None
    n = float(len(points))
    vis_vals = [p.visibility for p in points if p.visibility is not None]
    mean_vis = float(sum(vis_vals) / len(vis_vals)) if vis_vals else None
    return LandmarkPoint(
        x=sum(p.x for p in points) / n,
        y=sum(p.y for p in points) / n,
        z=sum(p.z for p in points) / n,
        visibility=mean_vis,
    )


def euclidean_distance_2d(a: LandmarkPoint, b: LandmarkPoint) -> float:
    """Compute planar Euclidean distance between two landmarks."""
    return math.hypot(a.x - b.x, a.y - b.y)


def compute_shoulder_geometry(
    joints: dict[UpperBodyJointName, LandmarkPoint | None],
) -> tuple[LandmarkPoint | None, float | None]:
    """Compute shoulder midpoint and inter-shoulder width for hip-independent cross-dataset scaling."""
    ls = joints.get("left_shoulder")
    rs = joints.get("right_shoulder")
    shoulder_pts = [p for p in (ls, rs) if p is not None]
    shoulder_mid = _midpoint(shoulder_pts)
    if ls is not None and rs is not None:
        return shoulder_mid, euclidean_distance_2d(ls, rs)
    return shoulder_mid, None


def compute_torso_geometry(
    joints: dict[UpperBodyJointName, LandmarkPoint | None],
) -> tuple[LandmarkPoint | None, float | None]:
    """Compute torso midpoint and torso length (mid-shoulder to mid-hip, or shoulder fallback)."""
    ls = joints.get("left_shoulder")
    rs = joints.get("right_shoulder")
    lh = joints.get("left_hip")
    rh = joints.get("right_hip")

    shoulder_mid, shoulder_width = compute_shoulder_geometry(joints)
    hip_pts = [p for p in (lh, rh) if p is not None]
    hip_mid = _midpoint(hip_pts)

    if shoulder_mid is not None and hip_mid is not None:
        torso_center = _midpoint([shoulder_mid, hip_mid])
        torso_length = euclidean_distance_2d(shoulder_mid, hip_mid)
        return torso_center, torso_length

    if shoulder_width is not None:
        # Fallback when hips are out of frame in upper-body webcam or Kinect v2 framing.
        return shoulder_mid, shoulder_width

    if shoulder_mid is not None:
        return shoulder_mid, None
    if hip_mid is not None:
        return hip_mid, None
    return None, None


def build_upper_body_skeleton(
    joints: dict[UpperBodyJointName, LandmarkPoint | None],
    source_format: SkeletonSourceFormat = "canonical",
) -> UpperBodySkeleton:
    """Assemble an UpperBodySkeleton from canonical joints with explicit scale provenance."""
    normalized_joints: dict[UpperBodyJointName, LandmarkPoint | None] = {
        name: joints.get(name) for name in UPPER_BODY_JOINT_NAMES
    }
    valid_count = sum(1 for pt in normalized_joints.values() if pt is not None)
    valid_ratio = valid_count / float(len(UPPER_BODY_JOINT_NAMES))
    torso_center, torso_length = compute_torso_geometry(normalized_joints)
    _, shoulder_width = compute_shoulder_geometry(normalized_joints)

    has_shoulders = (
        normalized_joints.get("left_shoulder") is not None
        and normalized_joints.get("right_shoulder") is not None
    )
    has_hips = (
        normalized_joints.get("left_hip") is not None
        or normalized_joints.get("right_hip") is not None
    )
    if (
        (normalized_joints.get("left_shoulder") is not None or normalized_joints.get("right_shoulder") is not None)
        and has_hips
        and torso_length is not None
    ):
        ref_scale_type = "torso_length"
    elif has_shoulders and shoulder_width is not None:
        ref_scale_type = "shoulder_width"
    else:
        ref_scale_type = "none"

    return UpperBodySkeleton(
        source_format=source_format,
        joints=normalized_joints,
        torso_center=torso_center,
        torso_length=torso_length,
        shoulder_width=shoulder_width,
        reference_scale_type=ref_scale_type,  # type: ignore[arg-type]
        valid_joint_ratio=valid_ratio,
    )


def harmonize_upper_body(
    landmarks: Sequence[LandmarkPoint],
    source_format: SkeletonSourceFormat = "mediapipe_pose",
    min_visibility: float = 0.50,
) -> UpperBodySkeleton:
    """Map raw skeleton landmarks into the canonical 9-joint UpperBodySkeleton."""
    index_map = SKELETON_FORMAT_MAPS[source_format]
    joints: dict[UpperBodyJointName, LandmarkPoint | None] = {}

    for joint_name, idx in index_map.items():
        candidate = landmarks[idx] if 0 <= idx < len(landmarks) else None
        if _is_point_visible(candidate, min_visibility):
            joints[joint_name] = candidate
        else:
            joints[joint_name] = None

    if joints.get("head") is None and source_format == "mediapipe_pose" and landmarks:
        head_fallbacks = [
            landmarks[idx]
            for idx in _MEDIAPIPE_HEAD_FALLBACK_INDICES
            if idx < len(landmarks) and _is_point_visible(landmarks[idx], min_visibility)
        ]
        joints["head"] = _midpoint(head_fallbacks)

    return build_upper_body_skeleton(joints, source_format=source_format)
