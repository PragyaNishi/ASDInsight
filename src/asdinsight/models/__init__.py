"""Phase 4 modeling, augmentation, evaluation, explainability, and training pipelines."""

from asdinsight.models.augmentation import augment_frame_sequence, augment_training_records
from asdinsight.models.baselines import (
    MODEL_COMPLEXITY_RANKS,
    build_baseline_estimator,
    extract_feature_matrix,
    predict_positive_proba,
)
from asdinsight.models.evaluation import (
    compute_evaluation_metrics,
    compute_expected_calibration_error,
    compute_subgroup_metrics,
    select_model_by_one_se_rule,
    tune_sensitivity_threshold,
)
from asdinsight.models.explainability import (
    explain_sequence_prediction,
    explain_tabular_prediction,
)
from asdinsight.models.temporal import (
    OptionalDependencyError,
    TemporalCnnGruClassifier,
    TemporalStGcnAttentionClassifier,
    frames_to_pose_tensor,
    is_torch_available,
    records_to_pose_sequences,
)
from asdinsight.models.trainer import (
    ModelBundle,
    load_model_bundle,
    predict_screening_indicator,
    run_participant_cv_training,
    save_model_bundle,
)

__all__ = [
    "MODEL_COMPLEXITY_RANKS",
    "ModelBundle",
    "OptionalDependencyError",
    "TemporalCnnGruClassifier",
    "TemporalStGcnAttentionClassifier",
    "augment_frame_sequence",
    "augment_training_records",
    "build_baseline_estimator",
    "compute_evaluation_metrics",
    "compute_expected_calibration_error",
    "compute_subgroup_metrics",
    "explain_sequence_prediction",
    "explain_tabular_prediction",
    "extract_feature_matrix",
    "frames_to_pose_tensor",
    "is_torch_available",
    "load_model_bundle",
    "predict_positive_proba",
    "predict_screening_indicator",
    "records_to_pose_sequences",
    "run_participant_cv_training",
    "save_model_bundle",
    "select_model_by_one_se_rule",
    "tune_sensitivity_threshold",
]
