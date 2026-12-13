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
from asdinsight.models.experiments import (
    CORE_BEHAVIORAL_DOMAINS,
    DEFAULT_ABLATION_SCENARIOS,
    DEFAULT_ROBUSTNESS_GRID,
    evaluate_bundle_on_held_out,
    perturb_pose_records,
    run_ablation_suite,
    run_robustness_suite,
    summarize_cohort_explanations,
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
    "CORE_BEHAVIORAL_DOMAINS",
    "DEFAULT_ABLATION_SCENARIOS",
    "DEFAULT_ROBUSTNESS_GRID",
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
    "evaluate_bundle_on_held_out",
    "explain_sequence_prediction",
    "explain_tabular_prediction",
    "extract_feature_matrix",
    "frames_to_pose_tensor",
    "is_torch_available",
    "load_model_bundle",
    "perturb_pose_records",
    "predict_positive_proba",
    "predict_screening_indicator",
    "records_to_pose_sequences",
    "run_ablation_suite",
    "run_participant_cv_training",
    "run_robustness_suite",
    "save_model_bundle",
    "select_model_by_one_se_rule",
    "summarize_cohort_explanations",
    "tune_sensitivity_threshold",
]
