"""MediaPipe Solutions landmark detector backend and primary-subject face selector."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from asdinsight.config import LandmarkConfig
from asdinsight.schemas import LandmarkPoint

# MediaPipe FaceMesh 478-landmark layout (when refine_landmarks=True):
# 0..467 = canonical face mesh, 468..472 = right iris, 473..477 = left iris.
_BASE_FACE_LANDMARK_COUNT = 468
_RIGHT_IRIS_SLICE = slice(468, 473)
_LEFT_IRIS_SLICE = slice(473, 478)


@dataclass
class RawFrameDetections:
    """Unnormalized per-frame detections returned by a LandmarkDetectorBackend."""

    face_candidates: list[list[LandmarkPoint]] = field(default_factory=list)
    pose_landmarks: list[LandmarkPoint] = field(default_factory=list)
    left_hand_landmarks: list[LandmarkPoint] = field(default_factory=list)
    right_hand_landmarks: list[LandmarkPoint] = field(default_factory=list)
    hand_confidences: dict[str, float] = field(default_factory=dict)


class LandmarkDetectorBackend(Protocol):
    """Protocol abstracting landmark inference backends for testability and migration."""

    def detect(self, image_bgr: np.ndarray) -> RawFrameDetections:
        """Run multimodal landmark detection on a single BGR image."""
        ...

    def close(self) -> None:
        """Release underlying native detector resources."""
        ...


def is_valid_bgr_frame(image_bgr: np.ndarray | None) -> bool:
    """Verify an image array is a non-empty 3-channel finite uint8 BGR frame."""
    if not isinstance(image_bgr, np.ndarray):
        return False
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.size == 0:
        return False
    if image_bgr.shape[0] < 16 or image_bgr.shape[1] < 16:
        return False
    return True


def _landmark_bbox_and_center(
    points: list[LandmarkPoint],
) -> tuple[float, tuple[float, float]]:
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    area = max(0.0, max_x - min_x) * max(0.0, max_y - min_y)
    center = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)
    return area, center


def select_primary_face(
    face_candidates: list[list[LandmarkPoint]],
    previous_center: tuple[float, float] | None = None,
    enable_tracking: bool = True,
) -> tuple[list[LandmarkPoint], list[LandmarkPoint], list[LandmarkPoint], tuple[float, float] | None]:
    """Select the primary subject face and split optional refined iris landmarks."""
    if not face_candidates:
        return [], [], [], previous_center

    if len(face_candidates) == 1 or not enable_tracking:
        chosen = max(face_candidates, key=lambda pts: _landmark_bbox_and_center(pts)[0])
    else:
        def _score(pts: list[LandmarkPoint]) -> float:
            area, center = _landmark_bbox_and_center(pts)
            if previous_center is None:
                return area
            dist = ((center[0] - previous_center[0]) ** 2 + (center[1] - previous_center[1]) ** 2) ** 0.5
            # Favor larger faces while penalizing sudden jumps to background individuals.
            return area - 0.15 * dist

        chosen = max(face_candidates, key=_score)

    _, chosen_center = _landmark_bbox_and_center(chosen)
    if len(chosen) >= 478:
        face_pts = chosen[:_BASE_FACE_LANDMARK_COUNT]
        iris_right = chosen[_RIGHT_IRIS_SLICE]
        iris_left = chosen[_LEFT_IRIS_SLICE]
    else:
        face_pts = chosen
        iris_right = []
        iris_left = []
    return face_pts, iris_left, iris_right, chosen_center


def _convert_proto_landmarks(landmark_list: object) -> list[LandmarkPoint]:
    """Convert a MediaPipe NormalizedLandmarkList into typed LandmarkPoints."""
    points: list[LandmarkPoint] = []
    for lm in landmark_list.landmark:  # type: ignore[attr-defined]
        vis = float(lm.visibility) if hasattr(lm, "visibility") and lm.HasField("visibility") else None
        pres = float(lm.presence) if hasattr(lm, "presence") and lm.HasField("presence") else None
        # Clamp MediaPipe confidence fields defensively into [0, 1].
        if vis is not None:
            vis = max(0.0, min(1.0, vis))
        if pres is not None:
            pres = max(0.0, min(1.0, pres))
        points.append(
            LandmarkPoint(
                x=float(lm.x),
                y=float(lm.y),
                z=float(lm.z),
                visibility=vis,
                presence=pres,
            )
        )
    return points


class MediaPipeSolutionsBackend:
    """CPU-first MediaPipe Solutions wrapper for FaceMesh (+Iris), Pose, and Hands."""

    def __init__(self, config: LandmarkConfig) -> None:
        import mediapipe as mp

        self._config = config
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=config.static_image_mode,
            max_num_faces=config.max_num_faces,
            refine_landmarks=config.refine_face_landmarks,
            min_detection_confidence=config.min_face_detection_confidence,
            min_tracking_confidence=config.min_face_presence_confidence,
        )
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=config.static_image_mode,
            model_complexity=config.pose_model_complexity,
            smooth_landmarks=False,  # Temporal smoothing is handled explicitly in normalizer.py
            min_detection_confidence=config.min_pose_detection_confidence,
            min_tracking_confidence=config.min_pose_presence_confidence,
        )
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=config.static_image_mode,
            max_num_hands=config.max_num_hands,
            min_detection_confidence=config.min_hand_detection_confidence,
            min_tracking_confidence=config.min_hand_presence_confidence,
        )
        self._closed = False

    def __enter__(self) -> MediaPipeSolutionsBackend:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def detect(self, image_bgr: np.ndarray) -> RawFrameDetections:
        """Extract raw face, iris, pose, and left/right hand landmarks from a BGR frame."""
        if self._closed:
            raise RuntimeError("Cannot call detect() on a closed MediaPipeSolutionsBackend")
        if not is_valid_bgr_frame(image_bgr):
            return RawFrameDetections()

        if image_bgr.dtype != np.uint8:
            image_bgr = np.clip(image_bgr, 0, 255).astype(np.uint8)

        import cv2

        image_rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

        face_res = self._face_mesh.process(image_rgb)
        pose_res = self._pose.process(image_rgb)
        hands_res = self._hands.process(image_rgb)

        face_candidates: list[list[LandmarkPoint]] = []
        if face_res.multi_face_landmarks:
            face_candidates = [
                _convert_proto_landmarks(face_lms)
                for face_lms in face_res.multi_face_landmarks
            ]

        pose_landmarks: list[LandmarkPoint] = []
        if pose_res.pose_landmarks:
            pose_landmarks = _convert_proto_landmarks(pose_res.pose_landmarks)

        left_hand: list[LandmarkPoint] = []
        right_hand: list[LandmarkPoint] = []
        hand_confidences: dict[str, float] = {}

        if hands_res.multi_hand_landmarks and hands_res.multi_handedness:
            for hand_lms, handedness in zip(
                hands_res.multi_hand_landmarks,
                hands_res.multi_handedness,
            ):
                if not handedness.classification:
                    continue
                cls_info = handedness.classification[0]
                label = str(cls_info.label).strip().lower()
                score = max(0.0, min(1.0, float(cls_info.score)))
                pts = _convert_proto_landmarks(hand_lms)

                if label == "left" and score >= hand_confidences.get("left", -1.0):
                    left_hand = pts
                    hand_confidences["left"] = score
                elif label == "right" and score >= hand_confidences.get("right", -1.0):
                    right_hand = pts
                    hand_confidences["right"] = score

        return RawFrameDetections(
            face_candidates=face_candidates,
            pose_landmarks=pose_landmarks,
            left_hand_landmarks=left_hand,
            right_hand_landmarks=right_hand,
            hand_confidences=hand_confidences,
        )

    def close(self) -> None:
        """Close underlying MediaPipe graphs safely."""
        if not self._closed:
            self._face_mesh.close()
            self._pose.close()
            self._hands.close()
            self._closed = True
