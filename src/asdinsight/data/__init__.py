"""Permitted dataset adapters, participant-level splits, and E1/E2 validation helpers."""

from asdinsight.data.adapters import (
    load_childplay_gaze,
    load_dataset_source,
    load_dream,
    load_mmasd,
    load_mmdb_rtn,
    load_ssbd,
)
from asdinsight.data.registry import DATASET_LIMITS_REGISTRY, get_dataset_limits
from asdinsight.data.splits import (
    DataLeakageError,
    assert_no_subject_leakage,
    generate_group_kfold_splits,
    generate_loso_splits,
    make_participant_train_val_test_split,
    verify_split_integrity,
)
from asdinsight.data.validation import (
    evaluate_e1_skeleton_stability,
    evaluate_e2_indicators,
    fit_train_only_indicator_references,
)

__all__ = [
    "DATASET_LIMITS_REGISTRY",
    "DataLeakageError",
    "assert_no_subject_leakage",
    "evaluate_e1_skeleton_stability",
    "evaluate_e2_indicators",
    "fit_train_only_indicator_references",
    "generate_group_kfold_splits",
    "generate_loso_splits",
    "get_dataset_limits",
    "load_childplay_gaze",
    "load_dataset_source",
    "load_dream",
    "load_mmasd",
    "load_mmdb_rtn",
    "load_ssbd",
    "make_participant_train_val_test_split",
    "verify_split_integrity",
]
