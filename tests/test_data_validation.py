"""Unit tests for E1 (skeleton availability/stability) and E2 (indicator sanity & train-only refs)."""

from __future__ import annotations

import math

import pytest

from asdinsight.config import load_app_config
from asdinsight.data.splits import DataLeakageError, make_participant_train_val_test_split
from asdinsight.data.validation import (
    evaluate_e1_skeleton_stability,
    evaluate_e2_indicators,
)
from asdinsight.landmarks.normalizer import normalize_frame_landmarks
from asdinsight.landmarks.skeleton import harmonize_upper_body
from asdinsight.schemas import (
    AudioCueEvent,
    FrameLandmarks,
    LandmarkPoint,
    NormalizedSampleRecord,
    SkeletonSourceFormat,
)


def _build_synthetic_skeleton_frames(
    source_format: SkeletonSourceFormat,
    *,
    num_frames: int = 30,
    wrist_freq_hz: float = 2.0,
    drop_wrist: bool = False,
) -> list[FrameLandmarks]:
    frames: list[FrameLandmarks] = []
    for i in range(num_frames):
        t = i / 15.0
        dy = 0.08 * math.sin(2.0 * math.pi * wrist_freq_hz * t)
        if source_format == "openpose_body25":
            raw = [LandmarkPoint(x=0.0, y=0.0, visibility=0.0) for _ in range(25)]
            coords = {
                0: (0.50, 0.20, 0.95),
                5: (0.60, 0.40, 0.95),
                2: (0.40, 0.40, 0.95),
                6: (0.65, 0.55, 0.90),
                3: (0.35, 0.55, 0.90),
                7: (0.70, 0.60 + dy, 0.0 if drop_wrist else 0.90),
                4: (0.30, 0.60 + dy, 0.0 if drop_wrist else 0.90),
                12: (0.56, 0.80, 0.95),
                9: (0.44, 0.80, 0.95),
            }
        else:  # kinect_v2
            raw = [LandmarkPoint(x=0.0, y=0.0, visibility=0.0) for _ in range(25)]
            coords = {
                3: (0.50, 0.20, 0.95),
                4: (0.60, 0.40, 0.95),
                8: (0.40, 0.40, 0.95),
                5: (0.65, 0.55, 0.90),
                9: (0.35, 0.55, 0.90),
                6: (0.70, 0.60 + dy, 0.0 if drop_wrist else 0.90),
                10: (0.30, 0.60 + dy, 0.0 if drop_wrist else 0.90),
                12: (0.56, 0.80, 0.95),
                16: (0.44, 0.80, 0.95),
            }
        for idx, (x, y, vis) in coords.items():
            raw[idx] = LandmarkPoint(x=x, y=y, z=0.0, visibility=vis)

        ub = harmonize_upper_body(raw, source_format=source_format, min_visibility=0.5)
        fr = FrameLandmarks(
            frame_index=i,
            timestamp_sec=t,
            subject_detected=True,
            pose_detected=True,
            face_detected=True,
            head_pose_euler={"yaw": 5.0 if i < 15 else 25.0, "pitch": 0.0, "roll": 0.0},
            pose_landmarks=raw,
            upper_body=ub,
        )
        frames.append(normalize_frame_landmarks(fr))
    return frames


def test_e1_skeleton_stability_across_formats() -> None:
    rec_op = NormalizedSampleRecord(
        sample_id="mmasd_1",
        dataset_source="MMASD",
        subject_id="p1",
        source_format="openpose_body25",
        frames=_build_synthetic_skeleton_frames("openpose_body25", drop_wrist=False),
    )
    rec_kin = NormalizedSampleRecord(
        sample_id="dream_1",
        dataset_source="DREAM",
        subject_id="p2",
        source_format="kinect_v2",
        frames=_build_synthetic_skeleton_frames("kinect_v2", drop_wrist=False),
    )
    rec_low = NormalizedSampleRecord(
        sample_id="low_1",
        dataset_source="MMASD",
        subject_id="p3",
        source_format="openpose_body25",
        frames=[
            FrameLandmarks(frame_index=0, timestamp_sec=0.0, subject_detected=False)
            for _ in range(5)
        ],
    )

    e1 = evaluate_e1_skeleton_stability([rec_op, rec_kin, rec_low], min_joint_availability=0.60)
    assert "openpose_body25" in e1.formats
    assert "kinect_v2" in e1.formats
    assert e1.formats["kinect_v2"].mean_joint_availability == pytest.approx(1.0)
    assert e1.formats["kinect_v2"].torso_length_cv == pytest.approx(0.0, abs=1e-6)
    assert "low_1" in e1.formats["openpose_body25"].low_availability_samples
    assert e1.passed is False  # openpose_body25 mean availability dragged to 0.5 < 0.60


def test_e2_indicator_validation_and_train_only_references() -> None:
    cfg = load_app_config()
    records = []
    for idx in range(6):
        fmt: SkeletonSourceFormat = "openpose_body25" if idx % 2 == 0 else "kinect_v2"
        src = "MMASD" if idx % 2 == 0 else "DREAM"
        records.append(
            NormalizedSampleRecord(
                sample_id=f"rec_{idx}",
                dataset_source=src,  # type: ignore[arg-type]
                subject_id=f"subj_{idx}",
                source_format=fmt,
                label=idx % 2,
                frames=_build_synthetic_skeleton_frames(fmt, num_frames=30, wrist_freq_hz=2.0),
                audio_cues=[AudioCueEvent(onset_sec=0.8, source="synthetic_test")],
            )
        )

    split = make_participant_train_val_test_split(
        records, train_fraction=0.66, val_fraction=0.17, test_fraction=0.17, random_seed=42
    )
    results, e2 = evaluate_e2_indicators(
        records,
        train_indices=split.train_indices,
        held_out_indices=split.val_indices + split.test_indices,
        app_config=cfg,
    )

    assert len(results) == 6
    assert e2.num_successful_extractions == 6
    assert e2.sanity_checks_passed is True
    assert e2.sanity_failures == []
    assert e2.train_subject_count == len(split.train_subjects)
    assert "motor_repetitive__wrist_movement_energy" in e2.train_only_reference_quantiles
    assert not any(
        k.startswith("facial_affect__") for k in e2.train_only_reference_quantiles
    )

    # Passing overlapping train/held_out subjects must trigger DataLeakageError
    with pytest.raises(DataLeakageError):
        evaluate_e2_indicators(
            records,
            train_indices=[0, 1, 2],
            held_out_indices=[2, 3],
            app_config=cfg,
        )
