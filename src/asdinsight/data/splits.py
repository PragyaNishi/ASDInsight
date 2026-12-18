"""Strict participant-level train/val/test, GroupKFold, and LOSO splitting with leakage checks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold

from asdinsight.schemas import NormalizedSampleRecord, ParticipantSplit


class DataLeakageError(ValueError):
    """Raised when the same participant (or protected group) appears across split boundaries."""


def assert_no_subject_leakage(
    train_subjects: set[str] | Sequence[str],
    val_subjects: set[str] | Sequence[str],
    test_subjects: set[str] | Sequence[str],
) -> None:
    """Assert pairwise disjointness across train, validation, and test participant IDs."""
    tr = set(train_subjects)
    va = set(val_subjects)
    te = set(test_subjects)

    tv = tr & va
    tt = tr & te
    vt = va & te
    if tv or tt or vt:
        raise DataLeakageError(
            "Participant leakage detected across splits: "
            f"train&val={sorted(tv)}, train&test={sorted(tt)}, val&test={sorted(vt)}"
        )


def verify_split_integrity(
    records: Sequence[NormalizedSampleRecord],
    split: ParticipantSplit,
) -> None:
    """Verify both index disjointness and strict participant-ID disjointness."""
    tr_idx = set(split.train_indices)
    va_idx = set(split.val_indices)
    te_idx = set(split.test_indices)
    if (tr_idx & va_idx) or (tr_idx & te_idx) or (va_idx & te_idx):
        raise DataLeakageError("Sample indices overlap across train/val/test splits.")

    tr_subj = {records[i].subject_id for i in split.train_indices}
    va_subj = {records[i].subject_id for i in split.val_indices}
    te_subj = {records[i].subject_id for i in split.test_indices}
    assert_no_subject_leakage(tr_subj, va_subj, te_subj)


def _group_indices_by_subject(
    records: Sequence[NormalizedSampleRecord],
) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        sid = rec.subject_id.strip()
        if not sid:
            raise ValueError(f"Record index {idx} ('{rec.sample_id}') has an empty subject_id.")
        grouped[sid].append(idx)
    return dict(grouped)


def make_participant_train_val_test_split(
    records: Sequence[NormalizedSampleRecord],
    *,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_seed: int = 42,
    stratify_by_label: bool = True,
) -> ParticipantSplit:
    """Split records strictly by participant ID into train, validation, and test partitions."""
    if abs((train_fraction + val_fraction + test_fraction) - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.0")

    subject_to_indices = _group_indices_by_subject(records)
    subjects = sorted(subject_to_indices.keys())
    min_required_subjects = 3 if val_fraction > 0.0 else 2
    if len(subjects) < min_required_subjects:
        raise ValueError(
            f"Need at least {min_required_subjects} unique participants for requested split, "
            f"got {len(subjects)}."
        )

    rng = np.random.default_rng(random_seed)

    # Group subjects by majority/first label when stratification is possible
    can_stratify = stratify_by_label and all(records[idxs[0]].label is not None for idxs in subject_to_indices.values())
    buckets: dict[str, list[str]] = defaultdict(list)
    if can_stratify:
        for sid in subjects:
            lbl = str(records[subject_to_indices[sid][0]].label)
            buckets[lbl].append(sid)
    else:
        buckets["__all__"] = list(subjects)

    train_subjs: list[str] = []
    val_subjs: list[str] = []
    test_subjs: list[str] = []

    for bucket_subjs in buckets.values():
        arr = np.asarray(bucket_subjs, dtype=object)
        rng.shuffle(arr)
        shuffled = arr.tolist()
        n = len(shuffled)
        if n == 1:
            train_subjs.extend(shuffled)
            continue

        n_test = max(1, int(round(n * test_fraction))) if test_fraction > 0 else 0
        n_val = max(1, int(round(n * val_fraction))) if (val_fraction > 0 and n >= 3) else 0
        while (n - n_test - n_val) < 1:
            if n_val > 0:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break

        n_train = n - n_val - n_test
        train_subjs.extend(shuffled[:n_train])
        val_subjs.extend(shuffled[n_train : n_train + n_val])
        test_subjs.extend(shuffled[n_train + n_val :])

    # Ensure val and test are non-empty when global subject count permits
    if val_fraction > 0.0 and not val_subjs and len(train_subjs) > 1:
        val_subjs.append(train_subjs.pop())
    if test_fraction > 0.0 and not test_subjs and len(train_subjs) > 1:
        test_subjs.append(train_subjs.pop())

    train_idx = [i for s in sorted(train_subjs) for i in subject_to_indices[s]]
    val_idx = [i for s in sorted(val_subjs) for i in subject_to_indices[s]]
    test_idx = [i for s in sorted(test_subjs) for i in subject_to_indices[s]]

    split = ParticipantSplit(
        fold_index=0,
        split_name="holdout_train_val_test",
        strategy="participant_holdout",
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        train_subjects=sorted(train_subjs),
        val_subjects=sorted(val_subjs),
        test_subjects=sorted(test_subjs),
    )
    verify_split_integrity(records, split)
    return split


def generate_group_kfold_splits(
    records: Sequence[NormalizedSampleRecord],
    *,
    n_splits: int = 5,
    stratified: bool = True,
    random_seed: int = 42,
) -> list[ParticipantSplit]:
    """Generate GroupKFold / StratifiedGroupKFold splits strictly grouped by subject_id."""
    subject_to_indices = _group_indices_by_subject(records)
    num_subjects = len(subject_to_indices)
    if num_subjects < 2:
        raise ValueError(f"Need at least 2 unique participants for GroupKFold, got {num_subjects}.")
    effective_splits = min(n_splits, num_subjects)

    groups = np.asarray([r.subject_id for r in records], dtype=object)
    labels = [r.label for r in records]
    all_labeled = all(lbl is not None for lbl in labels)

    use_stratified = False
    y_arr = np.zeros(len(records), dtype=int)
    if stratified and all_labeled:
        unique_labels = sorted({str(lbl) for lbl in labels})
        if len(unique_labels) >= 2:
            label_map = {lbl: idx for idx, lbl in enumerate(unique_labels)}
            y_arr = np.asarray([label_map[str(lbl)] for lbl in labels], dtype=int)
            # Check each class has at least effective_splits distinct subjects
            subj_per_class = [
                len({records[i].subject_id for i, y in enumerate(y_arr) if y == cls_id})
                for cls_id in range(len(unique_labels))
            ]
            if min(subj_per_class) >= effective_splits:
                use_stratified = True

    if use_stratified:
        splitter = StratifiedGroupKFold(
            n_splits=effective_splits, shuffle=True, random_state=random_seed
        )
        strategy_name = "stratified_group_kfold"
    else:
        splitter = GroupKFold(n_splits=effective_splits)
        strategy_name = "group_kfold"

    splits: list[ParticipantSplit] = []
    x_dummy = np.zeros((len(records), 1), dtype=float)
    for fold_idx, (tr, te) in enumerate(splitter.split(x_dummy, y_arr, groups=groups)):
        tr_list = tr.tolist()
        te_list = te.tolist()
        split = ParticipantSplit(
            fold_index=fold_idx,
            split_name=f"fold_{fold_idx}",
            strategy=strategy_name,
            train_indices=tr_list,
            val_indices=[],
            test_indices=te_list,
            train_subjects=sorted({records[i].subject_id for i in tr_list}),
            val_subjects=[],
            test_subjects=sorted({records[i].subject_id for i in te_list}),
        )
        verify_split_integrity(records, split)
        splits.append(split)

    return splits


def generate_loso_splits(
    records: Sequence[NormalizedSampleRecord],
    *,
    group_by: Literal["subject_id", "dataset_source"] = "subject_id",
) -> list[ParticipantSplit]:
    """Generate Leave-One-Subject-Out (LOSO) or Leave-One-Dataset-Out (LODO) splits."""
    groups = np.asarray(
        [
            r.subject_id if group_by == "subject_id" else r.dataset_source
            for r in records
        ],
        dtype=object,
    )
    unique_groups = sorted(set(groups.tolist()))
    if len(unique_groups) < 2:
        raise ValueError(
            f"Need at least 2 unique '{group_by}' groups for leave-one-out, got {len(unique_groups)}."
        )

    splitter = LeaveOneGroupOut()
    x_dummy = np.zeros((len(records), 1), dtype=float)
    splits: list[ParticipantSplit] = []

    for fold_idx, (tr, te) in enumerate(splitter.split(x_dummy, groups=groups)):
        tr_list = tr.tolist()
        te_list = te.tolist()
        held_out_group = str(groups[te_list[0]])
        split = ParticipantSplit(
            fold_index=fold_idx,
            split_name=f"loso_{held_out_group}",
            strategy=f"leave_one_{group_by}_out",
            train_indices=tr_list,
            val_indices=[],
            test_indices=te_list,
            train_subjects=sorted({records[i].subject_id for i in tr_list}),
            val_subjects=[],
            test_subjects=sorted({records[i].subject_id for i in te_list}),
        )
        # Note: when group_by='subject_id', verify_split_integrity enforces zero participant leakage.
        # When group_by='dataset_source', dataset sources are disjoint and subject IDs are distinct across corpora.
        if group_by == "subject_id":
            verify_split_integrity(records, split)
        else:
            tr_src = {records[i].dataset_source for i in tr_list}
            te_src = {records[i].dataset_source for i in te_list}
            if tr_src & te_src:
                raise DataLeakageError("Dataset source leaked across LODO split.")
        splits.append(split)

    return splits
