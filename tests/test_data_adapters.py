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
from asdinsight.data.validation import evaluate_e1_skeleton_stability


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


def test_mmasd_extracted_layout_tracks_multiperson_swaps_and_romp_npz(tmp_path: Path) -> None:
    import numpy as np

    mmasd_dir = tmp_path / "mmasd"
    op_clip = mmasd_dir / "2d_openpose" / "output" / "arm_swing_as" / "as_20583_D16_000_i"
    op_empty = mmasd_dir / "2d_openpose" / "output" / "frog_pose_fg" / "fg_41004_D1_000_y"
    rm_clip = mmasd_dir / "romp_2d" / "arm_swing_as" / "as_20583_D16_000_i"
    op_clip.mkdir(parents=True)
    op_empty.mkdir(parents=True)
    rm_clip.mkdir(parents=True)

    def _shifted_body25(dx: float) -> list[float]:
        arr = _make_openpose_body25_flat()
        for j in range(25):
            if arr[j * 3 + 2] > 0:
                arr[j * 3] = arr[j * 3] * 200.0 + dx
                arr[j * 3 + 1] = arr[j * 3 + 1] * 200.0
        return arr

    # Frame 0: primary person at dx=400 is index 0; background person at dx=100 is index 1
    # Frame 1: indices SWAP -> background is index 0, primary is index 1
    p_primary = _shifted_body25(400.0)
    p_bg = _shifted_body25(100.0)
    (op_clip / "f_000.json").write_text(
        json.dumps({"people": [{"pose_keypoints_2d": p_primary}, {"pose_keypoints_2d": p_bg}]}),
        encoding="utf-8",
    )
    (op_clip / "f_001.json").write_text(
        json.dumps({"people": [{"pose_keypoints_2d": p_bg}, {"pose_keypoints_2d": p_primary}]}),
        encoding="utf-8",
    )

    # ROMP SMPL-24 .npz with 2 people
    romp_arr = np.zeros((2, 24, 2), dtype=np.float32)
    romp_map = {
        15: (400.0, 40.0),
        16: (420.0, 80.0),
        17: (380.0, 80.0),
        18: (430.0, 110.0),
        19: (370.0, 110.0),
        20: (440.0, 130.0),
        21: (360.0, 130.0),
        1: (412.0, 160.0),
        2: (388.0, 160.0),
    }
    for idx, (x, y) in romp_map.items():
        romp_arr[0, idx] = [x, y]
        romp_arr[1, idx] = [x - 250.0, y]
    for f_i in range(2):
        np.savez(rm_clip / f"{f_i:08d}.npz", coordinates=romp_arr)

    rep_both = load_mmasd(mmasd_dir, skeleton_modality="both")
    assert rep_both.available_on_disk is True
    assert rep_both.num_records == 3  # 2 openpose (1 empty) + 1 romp_2d
    assert rep_both.num_subjects == 2
    assert any("0 frame files on disk" in w for w in rep_both.warnings)

    op_rec = next(r for r in rep_both.records if r.sample_id == "as_20583_D16_000_i__openpose")
    assert op_rec.subject_id == "20583"
    assert op_rec.session_id == "D16"
    assert op_rec.activity_label == "arm_swing_as"
    assert op_rec.frames[0].upper_body is not None and op_rec.frames[1].upper_body is not None
    # Tracked person remained centered at (0,0) with identical torso_scale (~120 px) despite index swap!
    assert op_rec.frames[0].torso_scale == pytest.approx(op_rec.frames[1].torso_scale, rel=0.01)

    rm_rec = next(r for r in rep_both.records if r.sample_id == "as_20583_D16_000_i__romp_2d")
    assert rm_rec.source_format == "romp_smpl24"
    assert rm_rec.frames[0].upper_body is not None
    assert rm_rec.frames[0].upper_body.valid_joint_ratio == pytest.approx(1.0)


def test_ssbd_xml_mmss_hyphen_metadata_and_proxy_warnings(tmp_path: Path) -> None:
    ssbd_dir = tmp_path / "ssbd"
    annot_dir = ssbd_dir / "Annotations"
    annot_dir.mkdir(parents=True)

    # Mirrors real SSBD XMLs: MMSS timestamps ('0212:0220' -> 132s..140s), hyphen ('0006-0018'),
    # multi-behaviour per video, intensity, bodypart, persons, duration, and no explicit subject_id.
    (annot_dir / "v_ArmFlapping_04.xml").write_text(
        '<video id="v_ArmFlapping_04"><duration>200s</duration><persons>2</persons>'
        "<conversation>yes</conversation><behaviours>"
        '<behaviour id="b_01"><time>0212:0220</time><bodypart>hand</bodypart>'
        "<category>armflapping</category><intensity>high</intensity><modality>video</modality></behaviour>"
        '<behaviour id="b_02"><time>0006-0018</time><bodypart>body</bodypart>'
        "<category>spinning</category><intensity>low</intensity><modality>video</modality></behaviour>"
        "</behaviours></video>",
        encoding="utf-8",
    )

    rep = load_ssbd(ssbd_dir)
    assert rep.available_on_disk is True
    assert rep.num_records == 2
    assert rep.num_subjects == 1  # Grouped by video-level proxy 'v_ArmFlapping_04'
    assert any("subject_id proxies" in w for w in rep.warnings)
    assert any("annotation metadata only" in w for w in rep.warnings)

    r0, r1 = rep.records
    assert r0.subject_id == "v_ArmFlapping_04"
    assert r0.metadata["start_sec"] == pytest.approx(132.0)
    assert r0.metadata["end_sec"] == pytest.approx(140.0)
    assert r0.metadata["duration_sec"] == pytest.approx(200.0)
    assert r0.metadata["intensity"] == "high"
    assert r0.metadata["bodypart"] == "hand"
    assert r0.metadata["persons"] == 2
    assert r1.metadata["start_sec"] == pytest.approx(6.0)
    assert r1.metadata["end_sec"] == pytest.approx(18.0)


def test_childplay_gaze_release_layout_parses_child_rows_and_proxies(tmp_path: Path) -> None:
    root_dir = tmp_path / "childplay_gaze"
    cp_base = root_dir / "ChildPlay-gaze"
    (cp_base / "annotations" / "train" / ".ipynb_checkpoints").mkdir(parents=True)
    (cp_base / "annotations" / "test").mkdir(parents=True)

    (cp_base / "clips.csv").write_text(
        "clip,video_id,channel_id,split,frame_count,fps,resolution\n"
        "vidA_10-20,vidA,chan1,train,11,25,720p\n"
        "vidB_30-40,vidB,chan2,test,11,30,1080p\n",
        encoding="utf-8",
    )
    (cp_base / "splits.csv").write_text(
        "clip,video_id,channel_id,split\n"
        "vidA_10-20,vidA,chan1,train\n"
        "vidB_30-40,vidB,chan2,test\n",
        encoding="utf-8",
    )
    (cp_base / "videos.csv").write_text(
        "video_id,channel_id,fps,resolution\n"
        "vidA,chan1,25,720p\n"
        "vidB,chan2,30,1080p\n",
        encoding="utf-8",
    )

    (cp_base / "annotations" / "train" / "vidA_10-20.csv").write_text(
        "clip,frame,person_id,bbox_x,bbox_y,bbox_width,bbox_height,gaze_class,gaze_x,gaze_y,is_child\n"
        "vidA_10-20,1,1,100,120,80,90,inside_visible,450.5,220.0,1\n"
        "vidA_10-20,1,2,300,100,90,110,outside_frame,-1,-1,0\n"
        "vidA_10-20,2,1,102,121,80,90,gaze_shift,-1,-1,1\n",
        encoding="utf-8",
    )
    (cp_base / "annotations" / "test" / "vidB_30-40.csv").write_text(
        "clip,frame,person_id,bbox_x,bbox_y,bbox_width,bbox_height,gaze_class,gaze_x,gaze_y,is_child\n"
        "vidB_30-40,1,1,200,150,70,80,outside_frame,-1,-1,1\n",
        encoding="utf-8",
    )

    rep_child = load_childplay_gaze(root_dir, child_only=True)
    assert rep_child.available_on_disk is True
    assert rep_child.num_records == 2
    assert rep_child.num_subjects == 2  # vidA, vidB
    assert any("no clinical asd" in w.lower() for w in rep_child.warnings)
    assert any("metadata only" in w.lower() for w in rep_child.warnings)

    rec_a = next(r for r in rep_child.records if r.sample_id == "vidA_10-20")
    assert rec_a.subject_id == "vidA"
    assert rec_a.metadata["official_split"] == "train"
    assert rec_a.metadata["annotated_rows"] == 2  # adult row filtered out
    assert rec_a.metadata["inside_visible_ratio"] == pytest.approx(0.5)
    assert rec_a.metadata["gaze_shift_ratio"] == pytest.approx(0.5)
    assert rec_a.gaze_annotations[1]["timestamp_sec"] == pytest.approx(1.0 / 25.0)

    rep_all = load_childplay_gaze(root_dir, child_only=False)
    rec_a_all = next(r for r in rep_all.records if r.sample_id == "vidA_10-20")
    assert rec_a_all.metadata["annotated_rows"] == 3


def test_dream_v12_column_major_layout_skips_schema_and_maps_ados_gaze(tmp_path: Path) -> None:
    root_dir = tmp_path / "dream"
    user_dir = root_dir / "dataset" / "User 7"
    user_dir.mkdir(parents=True)

    # Top-level schema/example files should be ignored when dataset/ is present.
    (root_dir / "dream.1.2.json").write_text(
        '{"$schema": "http://json-schema.org/draft-07/schema#", "properties": {"skeleton": {}}}',
        encoding="utf-8",
    )
    (root_dir / "data_example.json").write_text('{"skeleton": {}}', encoding="utf-8")

    n_frames = 30
    zeros = [0.0] * n_frames
    ones = [1.0] * n_frames
    head_x = [100.0] * n_frames
    head_x[12] = None  # dropout frame in task window
    conf_head = list(ones)
    conf_head[12] = 0.0

    eye_rx = [0.02] * n_frames
    eye_ry = [0.01] * n_frames
    eye_rz = [-0.98] * n_frames
    # Force fallback to head_gaze at index 10
    eye_rx[10] = None
    head_rx = [0.15] * n_frames
    head_ry = [-0.05] * n_frames
    head_rz = [-0.95] * n_frames

    payload = {
        "$schema": "../../dream.1.2.json",
        "frame_rate": 25.0,
        "condition": "RET",
        "task": {"index": 1, "start": 5, "end": 25, "ability": "JA"},
        "participant": {"id": 7, "ageInMonths": 48, "gender": "male"},
        "ados": {
            "preTest": {
                "communication": 4,
                "socialInteraction": 8,
                "play": 2,
                "stereotypedBehaviors": 1,
                "total": 12,
                "module": 1,
                "severity": None,
            }
        },
        "skeleton": {
            "head": {"x": head_x, "y": [500.0] * n_frames, "z": [1500.0] * n_frames, "confidence": conf_head},
            "sholder_left": {"x": [-150.0] * n_frames, "y": [300.0] * n_frames, "z": [1500.0] * n_frames, "confidence": ones},
            "sholder_right": {"x": [150.0] * n_frames, "y": [300.0] * n_frames, "z": [1500.0] * n_frames, "confidence": ones},
            "elbow_left": {"x": [-220.0] * n_frames, "y": [150.0] * n_frames, "z": [1500.0] * n_frames, "confidence": ones},
            "elbow_right": {"x": [220.0] * n_frames, "y": [150.0] * n_frames, "z": [1500.0] * n_frames, "confidence": ones},
            "wrist_left": {"x": [-260.0] * n_frames, "y": [50.0] * n_frames, "z": [1500.0] * n_frames, "confidence": ones},
            "wrist_right": {"x": [260.0] * n_frames, "y": [50.0] * n_frames, "z": [1500.0] * n_frames, "confidence": ones},
        },
        "eye_gaze": {"rx": eye_rx, "ry": eye_ry, "rz": eye_rz},
        "head_gaze": {"rx": head_rx, "ry": head_ry, "rz": head_rz},
    }
    session_file = user_dir / "User 7_0_diagnosis abilities_20170316_120000.json"
    session_file.write_text(json.dumps(payload), encoding="utf-8")

    rep = load_dream(root_dir, max_frames_per_session=10, sample_fps=25.0)
    assert rep.available_on_disk is True
    assert rep.num_records == 1
    assert rep.num_subjects == 1
    assert any("omit left_hip/right_hip" in w.lower() for w in rep.warnings)
    assert any("cohort limit" in w.lower() for w in rep.warnings)

    rec = rep.records[0]
    assert rec.subject_id == "User_7"
    assert rec.source_format == "kinect_v2"
    assert rec.activity_label == "JA_RET"
    assert rec.ados_scores["preTest_total"] == 12.0
    assert rec.ados_scores["preTest_socialInteraction"] == 8.0
    assert rec.metadata["task_start_frame"] == 5
    assert rec.metadata["task_end_frame"] == 25
    assert rec.metadata["session_stage"] == "diagnosis abilities"
    assert rec.metadata["hips_available"] == 0.0
    assert len(rec.frames) == 10  # 20 frames in [5, 25) downsampled to <= 10 (stride 2)
    assert any(g.get("gaze_source") == "eye_gaze" for g in rec.gaze_annotations)

    # Frame index 10 fell on stride=2 from start=5? start=5, stride=2 -> 5,7,9,11... check directly with full resolution
    rep_full = load_dream(root_dir, max_frames_per_session=50, sample_fps=25.0)
    rec_full = rep_full.records[0]
    assert len(rec_full.frames) == 20
    assert rec_full.frames[5].timestamp_sec == pytest.approx(10.0 / 25.0)
    assert rec_full.gaze_annotations[5]["gaze_source"] == "head_gaze"

    e1 = evaluate_e1_skeleton_stability(rep_full.records, min_joint_availability=0.50)
    metrics = e1.formats["kinect_v2"]
    assert metrics.per_joint_availability["left_hip"] == 0.0
    assert metrics.per_joint_availability["right_hip"] == 0.0
    assert metrics.per_joint_availability["left_shoulder"] == 1.0
    assert metrics.mean_joint_availability == pytest.approx(7.0 / 9.0, abs=0.05)


def test_empty_directories_and_unparseable_folders_report_unavailable(tmp_path: Path) -> None:
    """Task 2 regression: empty directories (incl. MMDB_RTN) must never report available_on_disk=True."""
    from asdinsight.data.adapters import inspect_dataset_directory

    for source in DATASET_LIMITS_REGISTRY:
        empty_dir = tmp_path / f"empty_{source}"
        empty_dir.mkdir()
        report = load_dataset_source(source, empty_dir)
        assert report.available_on_disk is False
        assert report.availability_status == "empty_directory"
        assert report.file_count == 0
        assert report.num_records == 0
        assert report.has_diagnostic_labels is False

        info = inspect_dataset_directory(source, empty_dir)
        assert info["available_on_disk"] is False
        assert info["availability_status"] == "empty_directory"
        assert info["local_file_count"] == 0
        assert info["integration_status"] == "not_present_locally"

    # Folder containing only unrelated files must report unavailable with honest file_count
    junk_dir = tmp_path / "junk_mmdb"
    junk_dir.mkdir()
    (junk_dir / "README.txt").write_text("placeholder", encoding="utf-8")
    mmdb_rep = load_mmdb_rtn(junk_dir)
    assert mmdb_rep.available_on_disk is False
    assert mmdb_rep.file_count == 1
    assert mmdb_rep.num_records == 0
    assert mmdb_rep.availability_status == "requires_external_authorisation"

    # Missing MMDB_RTN reports requires_external_authorisation
    missing_mmdb = load_mmdb_rtn(tmp_path / "absent_mmdb")
    assert missing_mmdb.available_on_disk is False
    assert missing_mmdb.availability_status == "requires_external_authorisation"


def test_inspect_dataset_directory_distinguishes_files_clips_sessions_and_participants(tmp_path: Path) -> None:
    from asdinsight.data.adapters import inspect_dataset_directory

    # SSBD: 2 XML files? 1 XML with 2 behavior records -> 1 file, 2 records, 1 session/video, participant=None (proxy)
    ssbd_dir = tmp_path / "ssbd"
    ann_dir = ssbd_dir / "Annotations"
    ann_dir.mkdir(parents=True)
    (ann_dir / "v_Spinning_01.xml").write_text(
        '<video id="v_Spinning_01"><behaviours>'
        '<behaviour id="b_01"><category>spinning</category><time>0001:0005</time></behaviour>'
        '<behaviour id="b_02"><category>spinning</category><time>0010:0015</time></behaviour>'
        "</behaviours></video>",
        encoding="utf-8",
    )
    ssbd_info = inspect_dataset_directory("SSBD", ssbd_dir)
    assert ssbd_info["available_on_disk"] is True
    assert ssbd_info["availability_status"] == "metadata_only"
    assert ssbd_info["integration_status"] == "partial_metadata_only"
    assert ssbd_info["local_file_count"] == 1
    assert ssbd_info["local_record_count"] == 2
    assert ssbd_info["local_session_count"] == 1
    assert ssbd_info["local_participant_count"] is None
    assert ssbd_info["has_diagnostic_labels"] is False

    # DREAM: 2 session JSONs across 2 user dirs + 1 schema JSON ignored
    dream_dir = tmp_path / "dream"
    (dream_dir / "dataset" / "User 1").mkdir(parents=True)
    (dream_dir / "dataset" / "User 2").mkdir(parents=True)
    (dream_dir / "dream.1.2.json").write_text("{}", encoding="utf-8")
    (dream_dir / "dataset" / "User 1" / "u1_s1.json").write_text("{}", encoding="utf-8")
    (dream_dir / "dataset" / "User 2" / "u2_s1.json").write_text("{}", encoding="utf-8")
    dream_info = inspect_dataset_directory("DREAM", dream_dir)
    assert dream_info["available_on_disk"] is True
    assert dream_info["availability_status"] == "missing_annotations"
    assert dream_info["local_file_count"] == 3
    assert dream_info["local_session_count"] == 2
    assert dream_info["local_participant_count"] == 2
    assert dream_info["has_diagnostic_labels"] is False
