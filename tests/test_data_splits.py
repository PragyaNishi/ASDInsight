"""Unit tests for participant-level splitting and data leakage enforcement."""

from __future__ import annotations

import pytest

from asdinsight.data.splits import (
    DataLeakageError,
    assert_no_subject_leakage,
    generate_group_kfold_splits,
    generate_loso_splits,
    make_participant_train_val_test_split,
    verify_split_integrity,
)
from asdinsight.schemas import NormalizedSampleRecord, ParticipantSplit


def _make_multi_clip_records() -> list[NormalizedSampleRecord]:
    # 10 participants, each with 3 clips/sessions, balanced across labels 0 and 1.
    records: list[NormalizedSampleRecord] = []
    sources = ["MMASD", "DREAM"]
    for subj_num in range(10):
        subject_id = f"child_{subj_num:02d}"
        label = subj_num % 2
        source = sources[subj_num % 2]
        for clip_num in range(3):
            records.append(
                NormalizedSampleRecord(
                    sample_id=f"{subject_id}_clip_{clip_num}",
                    dataset_source=source,  # type: ignore[arg-type]
                    subject_id=subject_id,
                    session_id=f"sess_{clip_num}",
                    label=label,
                )
            )
    return records


def test_participant_holdout_split_has_zero_subject_leakage() -> None:
    records = _make_multi_clip_records()
    split = make_participant_train_val_test_split(
        records,
        train_fraction=0.60,
        val_fraction=0.20,
        test_fraction=0.20,
        random_seed=42,
    )
    assert split.train_indices and split.val_indices and split.test_indices
    assert len(split.train_indices) + len(split.val_indices) + len(split.test_indices) == len(records)
    verify_split_integrity(records, split)

    # Same split reproducible across identical seed
    split_2 = make_participant_train_val_test_split(
        records,
        train_fraction=0.60,
        val_fraction=0.20,
        test_fraction=0.20,
        random_seed=42,
    )
    assert split == split_2


def test_group_kfold_and_loso_splits_never_leak_subjects() -> None:
    records = _make_multi_clip_records()

    gkf_splits = generate_group_kfold_splits(records, n_splits=5, stratified=True, random_seed=42)
    assert len(gkf_splits) == 5
    covered_test = set()
    for sp in gkf_splits:
        verify_split_integrity(records, sp)
        covered_test.update(sp.test_indices)
    assert covered_test == set(range(len(records)))

    loso_splits = generate_loso_splits(records, group_by="subject_id")
    assert len(loso_splits) == 10
    for sp in loso_splits:
        verify_split_integrity(records, sp)
        assert len(sp.test_subjects) == 1
        assert len(sp.test_indices) == 3

    lodo_splits = generate_loso_splits(records, group_by="dataset_source")
    assert len(lodo_splits) == 2


def test_leakage_assertion_detects_overlapping_subjects() -> None:
    with pytest.raises(DataLeakageError, match="leakage"):
        assert_no_subject_leakage({"s1", "s2"}, {"s2", "s3"}, {"s4"})

    records = _make_multi_clip_records()
    # Force clip 0 (child_00) into train and clip 1 (child_00) into test
    leaky_split = ParticipantSplit(
        fold_index=0,
        split_name="leaky",
        strategy="manual",
        train_indices=[0, 3],
        val_indices=[],
        test_indices=[1, 6],
        train_subjects=["child_00", "child_01"],
        val_subjects=[],
        test_subjects=["child_00", "child_02"],
    )
    with pytest.raises(DataLeakageError):
        verify_split_integrity(records, leaky_split)
