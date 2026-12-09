"""Unit tests for permitted dataset adapters, format normalization, and limit metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from asdinsight.data import (
    DATASET_LIMITS_REGISTRY,
    get_dataset_limits,
    load_childplay_gaze,
    load_dataset_source,
    load_dream,
    load_mmasd,
    load_mmdb_rtn,
    load_ssbd,
)


def _make_openpose_body25_flat(offset_y: float = 0.0) -> list[float]:
    pts = [0.0] * (25 * 3)
    mapping = {
        0: (0.50, 0.20 + offset_y, 0.95),  # head
        5: (0.60, 0.40 + offset_y, 0.95),  # left_shoulder
        2: (0.40, 0.40 + offset_y, 0.95),  # right_shoulder
        6: (0.65, 0.55 + offset_y, 0.90),  # left_elbow
        3: (0.35, 0.55 + offset_y, 0.90),  # right_elbow
        7: (0.70, 0.65 + offset_y, 0.90),  # left_wrist
        4: (0.30, 0.65 + offset_y, 0.90),  # right_wrist
        12: (0.56, 0.80 + offset_y, 0.95), # left_hip
        9: (0.44, 0.80 + offset_y, 0.95),  # right_hip
    }
    for idx, (x, y, c) in mapping.items():
        pts[idx * 3 : idx * 3 + 3] = [x, y, c]
    return pts


def test_registry_covers_all_planned_datasets_and_missing_dirs_safe(tmp_path: Path) -> None:
    assert set(DATASET_LIMITS_REGISTRY.keys()) == {
        "MMASD",
        "SSBD",
        "ChildPlay_Gaze",
        "DREAM",
        "MMDB_RTN",
    }
    for source in DATASET_LIMITS_REGISTRY:
        limits = get_dataset_limits(source)
        assert limits.requires_dua is True
        report = load_dataset_source(source, tmp_path / f"missing_{source}")
        assert report.available_on_disk is False
        assert report.num_records == 0
        assert len(report.warnings) >= 1


def test_mmasd_adapter_normalizes_openpose_and_enforces_subject_id(tmp_path: Path) -> None:
    mmasd_dir = tmp_path / "MMASD"
    skel_dir = mmasd_dir / "skeletons"
    skel_dir.mkdir(parents=True)

    sk_payload = {
        "frames": [
            {"frame_index": i, "timestamp_sec": i / 15.0, "pose_keypoints_2d": _make_openpose_body25_flat(0.01 * (i % 2))}
            for i in range(6)
        ]
    }
    (skel_dir / "s1.json").write_text(json.dumps(sk_payload), encoding="utf-8")

    # Row 2 omits subject_id and must be skipped with warning
    manifest = (
        "sample_id,subject_id,session_id,activity_label,label,ados_total,skeleton_path\n"
        "clip_1,subj_a,sess_1,arm_swing,1,14,skeletons/s1.json\n"
        "clip_bad,,sess_1,arm_swing,1,12,skeletons/s1.json\n"
    )
    (mmasd_dir / "manifest.csv").write_text(manifest, encoding="utf-8")

    report = load_mmasd(mmasd_dir)
    assert report.available_on_disk is True
    assert report.num_records == 1
    assert report.num_subjects == 1
    assert any("subject_id" in w for w in report.warnings)

    rec = report.records[0]
    assert rec.source_format == "openpose_body25"
    assert rec.ados_scores["ados_total"] == pytest.approx(14.0)
    assert len(rec.frames) == 6
    assert rec.frames[0].normalized is True
    assert rec.frames[0].upper_body is not None
    assert rec.frames[0].upper_body.torso_length == pytest.approx(1.0, abs=1e-4)


def test_ssbd_adapter_supports_xml_and_csv(tmp_path: Path) -> None:
    ssbd_dir = tmp_path / "SSBD"
    ssbd_dir.mkdir()
    xml_content = (
        '<video id="yt_101" subject_id="uploader_1">'
        "<behaviour><category>ArmFlapping</category><time>0.0:3.5</time></behaviour>"
        "</video>"
    )
    (ssbd_dir / "yt_101.xml").write_text(xml_content, encoding="utf-8")

    report = load_ssbd(ssbd_dir)
    assert report.available_on_disk is True
    assert report.num_records == 1
    assert report.records[0].subject_id == "uploader_1"
    assert report.records[0].activity_label == "ArmFlapping"
    assert report.records[0].metadata["end_sec"] == pytest.approx(3.5)


def test_childplay_gaze_adapter_converts_gaze_vector_and_euler(tmp_path: Path) -> None:
    cp_dir = tmp_path / "ChildPlay_Gaze"
    cp_dir.mkdir()
    csv_content = (
        "sample_id,subject_id,frame_index,timestamp_sec,yaw_deg,pitch_deg,gaze_target,looking_at_head\n"
        "cp_1,child_1,0,0.0,4.0,-2.0,person,1.0\n"
        "cp_1,child_1,1,0.1,32.0,5.0,toy,0.0\n"
    )
    (cp_dir / "annotations.csv").write_text(csv_content, encoding="utf-8")

    report = load_childplay_gaze(cp_dir)
    assert report.available_on_disk is True
    assert report.num_records == 1
    rec = report.records[0]
    assert len(rec.frames) == 2
    assert rec.frames[0].face_detected is True
    assert rec.frames[0].head_pose_euler is not None
    assert rec.frames[0].head_pose_euler["yaw"] == pytest.approx(4.0)
    assert rec.gaze_annotations[1]["gaze_target"] == "toy"


def test_dream_adapter_harmonizes_kinect_v2_and_gaze_vector(tmp_path: Path) -> None:
    dream_dir = tmp_path / "DREAM"
    dream_dir.mkdir()
    session_payload = {
        "subject_id": "dream_p01",
        "session_id": "sess_02",
        "activity_label": "joint_attention",
        "ados": {"ados_total": 11},
        "frames": [
            {
                "frame_index": i,
                "timestamp_sec": i / 15.0,
                "kinect_joints": {
                    "Head": [0.0, 0.6, 2.0, 1.0],
                    "ShoulderLeft": [-0.2, 0.3, 2.0, 1.0],
                    "ShoulderRight": [0.2, 0.3, 2.0, 1.0],
                    "ElbowLeft": [-0.3, 0.1, 2.0, 1.0],
                    "ElbowRight": [0.3, 0.1, 2.0, 1.0],
                    "WristLeft": [-0.35, -0.1, 2.0, 1.0],
                    "WristRight": [0.35, -0.1, 2.0, 1.0],
                    "HipLeft": [-0.15, -0.2, 2.0, 1.0],
                    "HipRight": [0.15, -0.2, 2.0, 1.0],
                },
                "gaze_vector": [0.0, 0.0, 1.0],
            }
            for i in range(4)
        ],
    }
    (dream_dir / "sess_02.json").write_text(json.dumps(session_payload), encoding="utf-8")

    report = load_dream(dream_dir)
    assert report.available_on_disk is True
    assert report.num_records == 1
    rec = report.records[0]
    assert rec.source_format == "kinect_v2"
    assert rec.ados_scores["ados_total"] == pytest.approx(11.0)
    assert rec.frames[0].normalized is True
    assert rec.frames[0].head_pose_euler is not None
    assert rec.frames[0].head_pose_euler["yaw"] == pytest.approx(0.0)


def test_mmdb_rtn_adapter_parses_conditional_audio_cues(tmp_path: Path) -> None:
    mmdb_dir = tmp_path / "MMDB_RTN"
    mmdb_dir.mkdir()
    cues_json = [
        {
            "sample_id": "rtn_01",
            "subject_id": "toddler_7",
            "audio_cues": [{"onset_sec": 1.2, "cue_label": "name_call"}],
            "frames": [
                {"frame_index": 0, "timestamp_sec": 1.0, "yaw_deg": 0.0},
                {"frame_index": 1, "timestamp_sec": 1.8, "yaw_deg": 28.0},
            ],
        }
    ]
    (mmdb_dir / "cues.json").write_text(json.dumps(cues_json), encoding="utf-8")

    report = load_mmdb_rtn(mmdb_dir)
    assert report.available_on_disk is True
    assert report.num_records == 1
    assert len(report.records[0].audio_cues) == 1
    assert report.records[0].audio_cues[0].source == "mmdb_rtn"
    assert report.records[0].audio_cues[0].onset_sec == pytest.approx(1.2)
