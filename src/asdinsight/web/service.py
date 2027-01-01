"""Privacy-first Phase 5 orchestration service for video/skeleton analysis and reporting."""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

from fastapi import UploadFile

from asdinsight.config import (
    PROJECT_ROOT,
    AppConfig,
    TrainingConfig,
    load_app_config,
    load_training_config,
)
from asdinsight.data.adapters import inspect_dataset_directory
from asdinsight.data.registry import DATASET_LIMITS_REGISTRY
from asdinsight.features.pipeline import (
    extract_behavioral_features,
    extract_behavioral_features_from_frames,
)
from asdinsight.landmarks.backend import LandmarkDetectorBackend
from asdinsight.landmarks.extractor import (
    extract_landmarks_from_frame_stream,
    to_landmark_coverage_stats,
)
from asdinsight.landmarks.normalizer import (
    interpolate_missing_landmarks,
    normalize_landmark_sequence,
    smooth_landmark_sequence,
)
from asdinsight.landmarks.skeleton import harmonize_upper_body
from asdinsight.models.explainability import (
    explain_sequence_prediction,
    explain_tabular_prediction,
)
from asdinsight.models.research_activity import (
    RESEARCH_ACTIVITY_DISCLAIMER,
    RESEARCH_ACTIVITY_LIMITATIONS,
    ActivityInputValidationError,
    ResearchActivityBundle,
    inspect_research_activity_features,
    load_research_evaluation_report,
    predict_research_activity,
    try_load_research_activity_bundle,
    validate_research_activity_domain_compatibility,
)
from asdinsight.models.temporal import frames_to_pose_tensor
from asdinsight.models.trainer import (
    ArtifactCompatibilityError,
    ArtifactIntegrityError,
    ModelBundle,
    load_model_bundle,
    predict_screening_indicator,
)
from asdinsight.schemas import (
    NON_DIAGNOSTIC_DISCLAIMER,
    AudioCueEvent,
    BehavioralFeatures,
    DashboardSummaryResponse,
    DatasetInfoSummary,
    DatasetSourceName,
    ExplanationReport,
    FrameLandmarks,
    LandmarkExtractionResult,
    ModalityAvailability,
    NormalizedSampleRecord,
    Prediction,
    PrivacyAudit,
    ProcessingStageStatus,
    QAReport,
    ResearchActivityEligibleAnalysisItem,
    ResearchActivityPredictionRequest,
    ResearchActivityPredictionResponse,
    ResearchActivityStatusResponse,
    ResearchEvaluationResponse,
    ScreeningAnalysisResult,
    SequenceAttributionSummary,
    SkeletonAnalysisRequest,
    UserSessionResponse,
    VideoQualityCheckResponse,
)
from asdinsight.video.loader import (
    VideoLoadOutcome,
    finalize_stream_metadata,
    open_video_stream,
)
from asdinsight.video.metadata import (
    InvalidContainerSignatureError,
    sanitize_filename,
    validate_container_signature,
)
from asdinsight.video.quality import (
    IncrementalQualityAccumulator,
    assess_video_quality,
    build_failed_qa_report,
)
from asdinsight.web.store import AuthenticationError, LocalStateStore


logger = logging.getLogger(__name__)
_SAFE_ANALYSIS_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class UploadValidationError(ValueError):
    """Raised when an uploaded media file violates extension or size limits."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _resolve_path(configured: Path) -> Path:
    return configured if configured.is_absolute() else (PROJECT_ROOT / configured)


def _compute_modality_availability(
    frames: Sequence[FrameLandmarks],
    *,
    video_metadata_available: bool,
    audio_cues: Sequence[AudioCueEvent],
) -> ModalityAvailability:
    face_ok = any(f.face_detected or f.head_pose_euler is not None for f in frames)
    iris_ok = any(bool(f.iris_left_landmarks or f.iris_right_landmarks) for f in frames)
    pose_ok = any(f.pose_detected or f.upper_body is not None for f in frames)
    hand_ok = any(f.left_hand_detected or f.right_hand_detected for f in frames)
    audio_ok = len(audio_cues) > 0

    missing: list[str] = []
    if not video_metadata_available:
        missing.append("raw_video")
    if not face_ok:
        missing.append("face_landmarks")
    if not iris_ok:
        missing.append("iris_landmarks")
    if not pose_ok:
        missing.append("pose_landmarks")
    if not hand_ok:
        missing.append("hand_landmarks")
    if not audio_ok:
        missing.append("audio_cues")

    return ModalityAvailability(
        video_metadata_available=video_metadata_available,
        face_landmarks_available=face_ok,
        iris_landmarks_available=iris_ok,
        pose_landmarks_available=pose_ok,
        hand_landmarks_available=hand_ok,
        audio_cues_available=audio_ok,
        missing_modalities=missing,
    )


class ScreeningPipelineService:
    """Ephemeral screening-support analyzer combining Phases 1-4 and non-diagnostic reporting."""

    def __init__(
        self,
        *,
        app_config: AppConfig | None = None,
        training_config: TrainingConfig | None = None,
        model_bundle: ModelBundle | None = None,
        research_activity_bundle: ResearchActivityBundle | None = None,
        backend_factory: Callable[[], LandmarkDetectorBackend] | None = None,
        max_cached_results: int = 128,
        auto_load_bundle: bool = True,
        auto_load_research_activity: bool = True,
        db_path: Path | str | None = None,
    ) -> None:
        self.app_config = app_config or load_app_config()
        self.training_config = training_config or load_training_config()
        self.backend_factory = backend_factory
        self.max_cached_results = max(1, max_cached_results)
        self.temp_root = _resolve_path(self.app_config.app.temp_dir)
        self.temp_root.mkdir(parents=True, exist_ok=True)
        resolved_db = (
            Path(db_path)
            if db_path is not None
            else _resolve_path(self.app_config.app.database_path)
        )
        legacy_db = self.temp_root / "asdinsight_state.sqlite3"
        if (
            db_path is None
            and legacy_db.exists()
            and not resolved_db.exists()
            and resolved_db.resolve() != legacy_db.resolve()
        ):
            logger.warning(
                "Legacy SQLite database found at '%s' while configured database_path is '%s'. "
                "Existing file was preserved untouched. Follow the manual migration guide to move existing data.",
                legacy_db,
                resolved_db,
            )
        self.store = LocalStateStore(resolved_db)
        self._last_maintenance_ts: float = 0.0
        self._results_cache: OrderedDict[str, tuple[str | None, ScreeningAnalysisResult]] = OrderedDict()

        if self.app_config.app.portfolio_mode:
            auto_load_bundle = False
            auto_load_research_activity = False

        self.model_bundle: ModelBundle | None = model_bundle
        self.model_state: str = "model_loaded" if self.model_bundle is not None else "no_model_trained"
        self.model_state_reason: str | None = None
        if self.model_bundle is None and auto_load_bundle:
            bundle_dir = _resolve_path(self.app_config.inference.model_bundle_dir)
            if (bundle_dir / "model_bundle.joblib").exists():
                try:
                    self.model_bundle = load_model_bundle(
                        bundle_dir,
                        expected_feature_schema_version=self.app_config.features.schema_version,
                        verify_checksum=True,
                    )
                    self.model_state = (
                        "model_trained_research_task"
                        if self.model_bundle.metadata.task_name not in ("unspecified", "asd_vs_td_screening")
                        else "model_loaded"
                    )
                except ArtifactCompatibilityError as exc:
                    self.model_state = "model_incompatible"
                    self.model_state_reason = str(exc)
                    logger.error("Model bundle incompatible: %s", exc)
                except (ArtifactIntegrityError, Exception) as exc:
                    self.model_state = "artifact_integrity_failed"
                    self.model_state_reason = str(exc)
                    logger.error("Model bundle failed integrity check and was not loaded: %s", exc)

        # Completely isolated non-diagnostic MMASD research activity-recognition workflow.
        # Loading this artifact NEVER changes self.model_bundle or model_loaded.
        self.research_activity_bundle: ResearchActivityBundle | None = research_activity_bundle
        if self.research_activity_bundle is not None:
            self.research_activity_status = ResearchActivityStatusResponse(
                available=True,
                status="experimental_ready",
                status_message=(
                    "MMASD experimental 11-class motor activity-recognition artifact loaded "
                    "(explicitly non-diagnostic research use only)."
                ),
                asd_diagnostic_model_status="unavailable" if self.model_bundle is None else "loaded",
                classes=list(self.research_activity_bundle.classes),
                expected_feature_names=list(self.research_activity_bundle.feature_names),
                expected_feature_count=len(self.research_activity_bundle.feature_names),
                provenance=self.research_activity_bundle.provenance,
                limitations=list(self.research_activity_bundle.limitations),
                disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
            )
        elif auto_load_research_activity:
            self.research_activity_bundle, self.research_activity_status = (
                try_load_research_activity_bundle(
                    expected_feature_schema_version=self.app_config.features.schema_version,
                )
            )
        else:
            self.research_activity_status = ResearchActivityStatusResponse(
                available=False,
                status="artifact_missing",
                status_message=(
                    "MMASD experimental activity-recognition artifact loading is disabled in this instance."
                ),
                asd_diagnostic_model_status="unavailable" if self.model_bundle is None else "loaded",
                limitations=list(RESEARCH_ACTIVITY_LIMITATIONS),
                disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
            )

    def get_research_activity_status(self) -> ResearchActivityStatusResponse:
        """Return isolated MMASD experimental activity-recognition status without server paths."""
        asd_status = "unavailable" if self.model_bundle is None else "loaded"
        return self.research_activity_status.model_copy(
            update={"asd_diagnostic_model_status": asd_status}
        )

    def get_research_evaluation_report(self) -> ResearchEvaluationResponse:
        """Return verified offline MMASD evaluation metrics & CM (strictly non-diagnostic)."""
        asd_status = "unavailable" if self.model_bundle is None else "loaded"
        if self.app_config.app.portfolio_mode:
            return ResearchEvaluationResponse(
                available=False,
                status="evaluation_missing",
                status_message=(
                    "Legacy v1 evaluation artifact is excluded from public cloud portfolio mode "
                    "pending dataset redistribution confirmation. Run locally with authorized "
                    "research artifacts to inspect the full legacy v1 evaluation."
                ),
                asd_diagnostic_model_status=asd_status,
                disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
            )
        report = load_research_evaluation_report(
            expected_feature_schema_version=self.app_config.features.schema_version,
        )
        return report.model_copy(update={"asd_diagnostic_model_status": asd_status})

    def list_research_activity_analyses_for_user(
        self,
        user_id: str,
        *,
        limit: int = 50,
    ) -> list[ResearchActivityEligibleAnalysisItem]:
        """List an authenticated user's own analyses with MMASD 27-feature eligibility metadata."""
        if self.research_activity_bundle is None:
            raise RuntimeError(self.research_activity_status.status_message)
        bundle = self.research_activity_bundle
        _, items = self.store.list_analyses_for_user(user_id, limit=limit)
        results: list[ResearchActivityEligibleAnalysisItem] = []
        for item in items:
            stored = self.store.get_analysis_with_owner(item.analysis_id)
            if stored is None or stored[0] != user_id:
                continue
            saved_result = stored[1]
            info = inspect_research_activity_features(bundle, saved_result.behavioral_features)
            domain_ok, domain_reason = validate_research_activity_domain_compatibility(
                saved_result.input_type
            )
            is_eligible = bool(info["eligible"]) and domain_ok
            elig_reason = str(info["eligibility_reason"]) if domain_ok else str(domain_reason)
            expected_n = len(bundle.feature_names)
            missing_n = len(info["missing_names"])
            results.append(
                ResearchActivityEligibleAnalysisItem(
                    analysis_id=item.analysis_id,
                    created_at_utc=item.created_at_utc,
                    input_type=item.input_type,
                    source_filename=item.source_filename,
                    qa_status=item.qa_status,
                    eligible=is_eligible,
                    eligibility_reason=elig_reason,
                    domain_compatible=domain_ok,
                    domain_compatibility_reason=domain_reason,
                    expected_feature_count=expected_n,
                    finite_feature_count=int(info["finite_count"]),
                    missing_feature_count=missing_n,
                    kinematic_finite_count=int(info["kinematic_finite"]),
                    finite_feature_ratio=round(float(info["finite_ratio"]), 4),
                    will_use_median_imputation=bool(is_eligible and missing_n > 0),
                    missing_feature_names=list(info["missing_names"]),
                    available_features=dict(info["available_features"]),
                )
            )
        return results

    def predict_research_activity_request(
        self,
        payload: ResearchActivityPredictionRequest,
        *,
        requesting_user_id: str | None,
    ) -> ResearchActivityPredictionResponse:
        """Run isolated experimental MMASD 11-class activity prediction (never diagnostic)."""
        if self.research_activity_bundle is None:
            raise RuntimeError(self.research_activity_status.status_message)

        if payload.analysis_id is not None:
            clean_id = payload.analysis_id.strip()
            if not _SAFE_ANALYSIS_ID_RE.match(clean_id):
                raise ActivityInputValidationError("Invalid analysis_id format.")
            saved = self.get_authorized_result(clean_id, requesting_user_id=requesting_user_id)
            if saved is None:
                raise KeyError(f"Analysis '{clean_id}' not found.")
            # Fail-closed server-side provenance check AFTER owner authorization (no existence leak).
            domain_ok, domain_reason = validate_research_activity_domain_compatibility(
                saved.input_type
            )
            if not domain_ok:
                raise ActivityInputValidationError(domain_reason)
            if saved.behavioral_features is None:
                raise ActivityInputValidationError(
                    f"Saved analysis '{clean_id}' has no extracted behavioral features."
                )
            pred = predict_research_activity(
                self.research_activity_bundle,
                saved.behavioral_features,
                source_input_type=saved.input_type,
                require_verified_source_provenance=True,
            )
        else:
            assert payload.features is not None
            pred = predict_research_activity(
                self.research_activity_bundle,
                payload.features,
            )

        asd_status = "unavailable" if self.model_bundle is None else "loaded"
        return pred.model_copy(update={"asd_diagnostic_model_status": asd_status})

    def close(self) -> None:
        """Close backing SQLite connection safely."""
        self.store.close()

    def run_maintenance_cleanup(self, *, force: bool = False) -> dict[str, int]:
        """Purge expired temp entries, expired sessions, and stale demo accounts."""
        now = time.monotonic()
        interval = float(self.app_config.app.session_cleanup_interval_sec)
        if not force and (now - self._last_maintenance_ts) < interval:
            return {
                "temp_entries_deleted": 0,
                "expired_sessions_deleted": 0,
                "stale_demo_users_deleted": 0,
            }
        self._last_maintenance_ts = now
        temp_removed = self.purge_expired_temp_files()
        db_stats = self.store.cleanup_expired_sessions_and_demo_users(
            demo_ttl_hours=self.app_config.app.demo_user_ttl_hours
        )
        return {
            "temp_entries_deleted": temp_removed,
            **db_stats,
        }

    def purge_expired_temp_files(self) -> int:
        """Remove any leftover temp entries exceeding app.temp_file_ttl_hours."""
        if not self.temp_root.exists():
            return 0
        ttl_sec = float(self.app_config.app.temp_file_ttl_hours) * 3600.0
        now = time.time()
        removed = 0
        db_resolved = self.store.db_path.resolve()
        db_parent = db_resolved.parent
        db_name = db_resolved.name
        legacy_name = "asdinsight_state.sqlite3"
        protected_names = {
            db_name,
            f"{db_name}-wal",
            f"{db_name}-shm",
            f"{db_name}-journal",
            legacy_name,
            f"{legacy_name}-wal",
            f"{legacy_name}-shm",
            f"{legacy_name}-journal",
        }
        protected_suffixes = (".sqlite3", ".sqlite", ".db", ".sqlite3-wal", ".sqlite3-shm", ".sqlite3-journal")
        for entry in list(self.temp_root.iterdir()):
            try:
                entry_resolved = entry.resolve()
                if entry_resolved == db_resolved:
                    continue
                if entry_resolved.parent == db_parent and entry.name in protected_names:
                    continue
                # Never delete legacy or arbitrary SQLite database files placed in temp_dir.
                if entry.is_file() and (
                    entry.name in protected_names
                    or entry.name.lower().endswith(protected_suffixes)
                ):
                    continue
                age = now - entry.stat().st_mtime
                if age >= ttl_sec:
                    if entry.is_dir():
                        shutil.rmtree(entry, ignore_errors=True)
                    else:
                        entry.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
        return removed

    def get_cached_result(self, analysis_id: str) -> ScreeningAnalysisResult | None:
        item = self._results_cache.get(analysis_id)
        return item[1] if item is not None else None

    def get_authorized_result(
        self, analysis_id: str, *, requesting_user_id: str | None
    ) -> ScreeningAnalysisResult | None:
        """Retrieve a report from SQLite or owner-scoped cache, strictly enforcing ownership."""
        if requesting_user_id is None:
            raise AuthenticationError(
                "Authentication required to access saved analysis reports.",
                status_code=401,
            )
        stored = self.store.get_analysis_with_owner(analysis_id)
        if stored is not None:
            owner_id, result = stored
            if owner_id is None or requesting_user_id != owner_id:
                raise AuthenticationError(
                    "You do not have permission to access another user's report.",
                    status_code=403,
                )
            return result
        cached = self._results_cache.get(analysis_id)
        if cached is not None:
            owner_id, result = cached
            if owner_id is None or requesting_user_id != owner_id:
                raise AuthenticationError(
                    "You do not have permission to access another user's report.",
                    status_code=403,
                )
            return result
        return None

    def _cache_result(
        self, result: ScreeningAnalysisResult, *, user_id: str | None = None
    ) -> None:
        # Anonymous public-demo runs are returned directly in the POST response
        # and are never stored in the shared lookup cache or SQLite history.
        if user_id is None:
            return
        self._results_cache[result.analysis_id] = (user_id, result)
        self._results_cache.move_to_end(result.analysis_id)
        while len(self._results_cache) > self.max_cached_results:
            self._results_cache.popitem(last=False)
        self.store.save_analysis(result, user_id=user_id)

    def get_dataset_inventory(self) -> list[DatasetInfoSummary]:
        """Inspect real local raw dataset availability alongside documented cohort boundaries."""
        if self.app_config.app.portfolio_mode:
            from asdinsight.web.portfolio_data import get_portfolio_dataset_inventory

            return get_portfolio_dataset_inventory()
        raw_root = _resolve_path(self.training_config.datasets.raw_data_dir)
        specs: list[tuple[DatasetSourceName, str, str, str, str, str]] = [
            (
                "MMASD",
                "mmasd",
                "MMASD (Multimodal ASD Dataset)",
                "Activity & motor behavior research across structured child therapy activities.",
                "2D OpenPose & ROMP skeleton coordinate sequences.",
                "Activity labels; no local ADOS-2 CSV or external TD screening controls.",
            ),
            (
                "DREAM",
                "dream",
                "DREAM Dataset",
                "Longitudinal robot-enhanced vs human therapy interaction research in children with ASD.",
                "Kinect v2 3D upper-body skeletons (no hips), eye/head gaze vectors, ADOS pre-test metadata.",
                "ADOS pre-test severity subscores & therapy conditions; lacks TD control group.",
            ),
            (
                "ChildPlay_Gaze",
                "childplay_gaze",
                "ChildPlay Gaze Dataset",
                "Naturalistic child-adult play recordings for gaze-direction and attention benchmark checks.",
                "Frame-level gaze target class, bounding boxes, and split CSV annotations.",
                "Gaze annotations only (0 local RGB frames); no ASD diagnostic labels.",
            ),
            (
                "SSBD",
                "ssbd",
                "SSBD (Self-Stimulatory Behavior Dataset)",
                "Repetitive movement category benchmarking (ArmFlapping, HeadBanging, Spinning).",
                "XML event timestamps, category & intensity annotations (raw videos excluded locally).",
                "Behavior-interval XML annotations only; lacks verified ASD vs TD diagnosis.",
            ),
            (
                "MMDB_RTN",
                "mmdb_rtn",
                "MMDB / Response-to-Name (Conditional)",
                "Evaluates head-orienting latency following examiner name-call audio cues.",
                "Conditional dyadic audio onset cues & video metadata subject to external DUA access.",
                "Requires authorized external dataset placement under data/raw/mmdb_rtn.",
            ),
        ]

        inventory: list[DatasetInfoSummary] = []
        for source, folder, title, purpose, modalities, ann_scope in specs:
            limits = DATASET_LIMITS_REGISTRY[source]
            folder_path = raw_root / folder
            inspected = inspect_dataset_directory(source, folder_path)
            local_file_count = int(inspected["local_file_count"])

            inventory.append(
                DatasetInfoSummary(
                    source=source,
                    display_name=title,
                    available_on_disk=bool(inspected["available_on_disk"]),
                    availability_status=inspected["availability_status"],
                    local_item_count=local_file_count,
                    local_file_count=local_file_count,
                    local_record_count=inspected["local_record_count"],
                    local_session_count=inspected["local_session_count"],
                    local_clip_count=inspected["local_clip_count"],
                    local_participant_count=inspected["local_participant_count"],
                    count_notes=str(inspected["count_notes"]),
                    has_diagnostic_labels=bool(inspected["has_diagnostic_labels"]),
                    requires_external_authorisation=bool(inspected["requires_external_authorisation"]),
                    integration_status=inspected["integration_status"],
                    purpose=purpose,
                    modalities=modalities,
                    annotations_scope=ann_scope,
                    cohort_scope=limits.cohort_scope,
                    diagnosis_label_scope=limits.diagnosis_label_scope,
                    known_limitations=list(limits.known_limitations),
                )
            )
        return inventory

    def get_dashboard_summary(self, user: UserSessionResponse) -> DashboardSummaryResponse:
        total, recent = self.store.list_analyses_for_user(user.user_id, limit=6)
        datasets = self.get_dataset_inventory()
        avail_count = sum(1 for d in datasets if d.available_on_disk)
        if self.model_bundle is not None:
            model_detail = (
                f"Loaded ModelBundle '{self.model_bundle.metadata.model_name}' "
                f"(version {self.model_bundle.metadata.model_version}, "
                f"task={self.model_bundle.metadata.task_name}, state={self.model_state})."
            )
        elif self.model_state == "model_incompatible":
            model_detail = f"Model bundle incompatible with current feature schema: {self.model_state_reason}"
        elif self.model_state == "artifact_integrity_failed":
            model_detail = f"Model bundle failed integrity verification and was refused: {self.model_state_reason}"
        else:
            model_detail = (
                "No calibrated ASD-vs-TD screening ModelBundle exists under artifacts/models/latest/ "
                f"(state={self.model_state}). OpenCV QA, MediaPipe landmarks, and behavioral indicators "
                "execute live; ML risk scoring remains honestly disabled until a validated bundle is supplied."
            )
        return DashboardSummaryResponse(
            user=user,
            total_analyses=total,
            recent_reports=recent,
            behavioral_domains_core=4,
            behavioral_domains_exploratory=1,
            model_loaded=self.model_bundle is not None,
            model_version=self.model_bundle.metadata.model_version if self.model_bundle else None,
            model_status_detail=model_detail,
            available_local_datasets=avail_count,
            total_registered_datasets=len(datasets),
            disclaimer=self.app_config.inference.disclaimer,
        )

    def _run_model_and_explain(
        self,
        *,
        analysis_id: str,
        frames: Sequence[FrameLandmarks],
        feat_result: object | None,
        behavioral_features: BehavioralFeatures | None,
        qa_report: QAReport | None,
        audio_cues: Sequence[AudioCueEvent],
    ) -> tuple[
        str,
        Prediction | None,
        ExplanationReport | None,
        SequenceAttributionSummary | None,
        list[str],
    ]:
        extra_warnings: list[str] = []

        if qa_report is not None and not qa_report.passed:
            msg = "Video quality assurance failed; indicator scoring skipped."
            if self.model_bundle is None:
                return msg, None, None, None, extra_warnings
            pred = Prediction(
                video_id=analysis_id,
                model_version=self.model_bundle.metadata.model_version,
                feature_schema_version=self.model_bundle.metadata.feature_schema_version,
                screening_score=None,
                indicator_tier="insufficient_quality",
                confidence=0.0,
                is_calibrated=self.model_bundle.metadata.is_calibrated,
                ood_warnings=list(qa_report.failure_reasons),
                disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
            )
            return msg, pred, None, None, extra_warnings

        if self.model_bundle is None:
            return (
                "No clinical screening ModelBundle is loaded; behavioral indicators extracted for research inspection only.",
                None,
                None,
                None,
                extra_warnings,
            )

        bundle = self.model_bundle
        if bundle.is_sequence_model:
            sample_rec = NormalizedSampleRecord(
                sample_id=analysis_id,
                dataset_source="MMASD",
                subject_id=analysis_id,
                frames=list(frames),
                audio_cues=list(audio_cues),
            )
            pred = predict_screening_indicator(
                bundle, sample_rec, app_config=self.app_config
            )
            if pred.indicator_tier == "insufficient_quality" or pred.screening_score is None:
                return (
                    "Sequence quality insufficient for scoring.",
                    pred,
                    None,
                    None,
                    extra_warnings,
                )
            seq_tensor = frames_to_pose_tensor(
                frames, max_seq_len=bundle.max_sequence_frames
            )
            seq_attr = explain_sequence_prediction(
                bundle.estimator,
                seq_tensor,
                video_id=analysis_id,
                model_name=bundle.metadata.model_name,
            )
            if not seq_attr.sanity_check_passed:
                extra_warnings.append(
                    f"Sequence attribution sanity check warning: {seq_attr.sanity_check_details}"
                )
            return (
                f"Scored with sequence model '{bundle.metadata.model_name}' (non-diagnostic).",
                pred,
                None,
                seq_attr,
                extra_warnings,
            )

        target_for_pred = feat_result if feat_result is not None else behavioral_features
        if target_for_pred is None:
            return (
                "Behavioral features unavailable; model scoring skipped.",
                Prediction(
                    video_id=analysis_id,
                    model_version=bundle.metadata.model_version,
                    feature_schema_version=bundle.metadata.feature_schema_version,
                    screening_score=None,
                    indicator_tier="insufficient_quality",
                    confidence=0.0,
                    is_calibrated=bundle.metadata.is_calibrated,
                    ood_warnings=["Behavioral feature extraction yielded no features."],
                    disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
                ),
                None,
                None,
                extra_warnings,
            )

        pred = predict_screening_indicator(
            bundle, target_for_pred, app_config=self.app_config
        )
        if pred.indicator_tier == "insufficient_quality" or pred.screening_score is None:
            return (
                "Insufficient modality/feature coverage for model scoring (returned insufficient_quality).",
                pred,
                None,
                None,
                extra_warnings,
            )

        expl, sanity_ok = explain_tabular_prediction(
            bundle.estimator,
            target_for_pred,
            bundle.metadata.feature_names,
            bundle.background_X,
            video_id=analysis_id,
            model_version=bundle.metadata.model_version,
            model_name=bundle.metadata.model_name,
            feature_schema_version=bundle.metadata.feature_schema_version,
            top_k=self.app_config.reporting.top_shap_factors,
            kernel_background_samples=self.training_config.modeling.explainability.kernel_background_samples,
            run_sanity_check=self.training_config.modeling.explainability.run_sanity_check,
        )
        if not sanity_ok:
            extra_warnings.append(
                f"Local SHAP additivity check exceeded tolerance (delta={expl.shap_sum_check_delta:.3f})."
            )
        return (
            f"Scored with tabular model '{bundle.metadata.model_name}' (non-diagnostic).",
            pred,
            expl,
            None,
            extra_warnings,
        )

    async def _stage_ephemeral_upload(
        self, upload_file: UploadFile
    ) -> tuple[str, str, Path, Path, float]:
        """Validate extension & size, write upload chunks into an isolated temp directory."""
        self.purge_expired_temp_files()
        raw_name = sanitize_filename(upload_file.filename)
        ext = Path(raw_name).suffix.lower()
        allowed = {e.lower() for e in self.app_config.video.allowed_extensions}
        if ext not in allowed:
            await upload_file.close()
            raise UploadValidationError(
                f"Unsupported video extension '{ext or '<none>'}'. Allowed: {sorted(allowed)}",
                status_code=400,
            )

        max_bytes = self.app_config.video.max_file_size_mb * 1024 * 1024
        analysis_id = uuid.uuid4().hex[:12]
        req_temp_dir = Path(
            tempfile.mkdtemp(prefix=f"ephemeral_{analysis_id}_", dir=str(self.temp_root))
        )
        temp_video_path = req_temp_dir / f"input{ext}"
        t_start = time.perf_counter()

        try:
            total_written = 0
            with temp_video_path.open("wb") as handle:
                while True:
                    chunk = await upload_file.read(64 * 1024)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_bytes:
                        raise UploadValidationError(
                            f"Uploaded video exceeds max limit of {self.app_config.video.max_file_size_mb} MB.",
                            status_code=413,
                        )
                    handle.write(chunk)
            if total_written == 0:
                raise UploadValidationError("Uploaded video file is empty (0 bytes).", status_code=400)
            try:
                validate_container_signature(temp_video_path, ext)
            except InvalidContainerSignatureError as exc:
                raise UploadValidationError(str(exc), status_code=400) from exc
        except Exception:
            await upload_file.close()
            shutil.rmtree(req_temp_dir, ignore_errors=True)
            raise

        upload_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return analysis_id, raw_name, req_temp_dir, temp_video_path, upload_ms

    async def check_video_quality_upload(
        self, upload_file: UploadFile
    ) -> VideoQualityCheckResponse:
        """Run fast pre-analysis OpenCV video QA (brightness, blur, duration) and wipe temp file."""
        analysis_id, raw_name, req_temp_dir, temp_video_path, _ = await self._stage_ephemeral_upload(
            upload_file
        )
        raw_deleted = False
        try:
            outcome, qa_report = assess_video_quality(
                path=temp_video_path, config=self.app_config, video_id=analysis_id
            )
        finally:
            await upload_file.close()
            shutil.rmtree(req_temp_dir, ignore_errors=True)
            raw_deleted = not req_temp_dir.exists()

        warnings: list[str] = []
        if not outcome.success and outcome.error_message:
            warnings.append(outcome.error_message)
        warnings.extend(qa_report.warnings)
        warnings.extend(qa_report.failure_reasons)

        return VideoQualityCheckResponse(
            video_id=analysis_id,
            source_filename=raw_name,
            passed=qa_report.passed,
            video_metadata=outcome.metadata,
            qa_report=qa_report,
            warnings=list(dict.fromkeys(warnings)),
            privacy=PrivacyAudit(
                ephemeral_processing_only=True,
                raw_media_deleted=raw_deleted,
                persistent_media_stored=False,
            ),
        )

    async def analyze_video_upload(
        self,
        upload_file: UploadFile,
        *,
        audio_cues: Sequence[AudioCueEvent] = (),
        user_id: str | None = None,
    ) -> ScreeningAnalysisResult:
        """Save upload strictly to a short-lived temp dir, run pipeline stages, then wipe raw video."""
        analysis_id, raw_name, req_temp_dir, temp_video_path, upload_ms = (
            await self._stage_ephemeral_upload(upload_file)
        )

        stages: list[ProcessingStageStatus] = [
            ProcessingStageStatus(
                stage="upload_video",
                label="Uploading video to isolated temp storage",
                status="completed",
                duration_ms=upload_ms,
                detail=f"Accepted '{raw_name}'.",
            )
        ]

        outcome = None
        qa_report = None
        extraction: LandmarkExtractionResult | None = None
        feat_result = None
        raw_deleted = False

        try:
            t_stream0 = time.perf_counter()
            qa_acc = IncrementalQualityAccumulator()
            with open_video_stream(
                path=temp_video_path,
                config=self.app_config,
                video_id=analysis_id,
            ) as stream:
                if (
                    not stream.success
                    or stream.metadata is None
                    or stream.frame_iterator is None
                    or stream.stats is None
                ):
                    stream_ms = round((time.perf_counter() - t_stream0) * 1000.0, 2)
                    outcome = VideoLoadOutcome(
                        video_id=analysis_id,
                        path=temp_video_path,
                        success=False,
                        error_code=stream.error_code or "video_ingestion_failed",
                        error_message=stream.error_message or "Video decoding failed.",
                    )
                    qa_report = build_failed_qa_report(
                        video_id=analysis_id,
                        path=temp_video_path,
                        error_code=outcome.error_code,
                        error_message=outcome.error_message,
                    )
                    stages.append(
                        ProcessingStageStatus(
                            stage="extract_frames",
                            label="Extracting frames & video metadata",
                            status="failed",
                            duration_ms=stream_ms,
                            detail=outcome.error_message or "Video decoding failed.",
                        )
                    )
                    extraction = LandmarkExtractionResult(
                        video_id=analysis_id,
                        schema_version=self.app_config.landmarks.schema_version,
                        success=False,
                        total_frames=0,
                        frames_with_subject=0,
                        frames_with_face=0,
                        frames_with_pose=0,
                        frames_with_left_hand=0,
                        frames_with_right_hand=0,
                        subject_coverage_ratio=0.0,
                        face_coverage_ratio=0.0,
                        pose_coverage_ratio=0.0,
                        max_consecutive_missing_frames=0,
                        mean_pose_visibility=None,
                        frames=[],
                        warnings=[],
                        error_code=outcome.error_code,
                        error_message=outcome.error_message,
                    )
                    stages.append(
                        ProcessingStageStatus(
                            stage="detect_landmarks",
                            label="Detecting body & facial landmarks",
                            status="skipped",
                            duration_ms=0.0,
                            detail="Skipped because frame extraction failed.",
                        )
                    )
                else:
                    backend = self.backend_factory() if self.backend_factory is not None else None
                    try:
                        extraction = extract_landmarks_from_frame_stream(
                            frames=stream.frame_iterator,
                            video_id=analysis_id,
                            config=self.app_config,
                            backend=backend,
                            frame_observer=lambda sampled: qa_acc.update(sampled.image_bgr),
                        )
                    finally:
                        if backend is not None and hasattr(backend, "close"):
                            backend.close()

                    metadata = finalize_stream_metadata(
                        stream.metadata,
                        stream.stats,
                        has_known_frame_count=stream.has_known_frame_count,
                    )
                    stream_ms = round((time.perf_counter() - t_stream0) * 1000.0, 2)
                    outcome = VideoLoadOutcome(
                        video_id=analysis_id,
                        path=temp_video_path,
                        success=True,
                        metadata=metadata,
                        sampling=None,  # Raw frames streamed and discarded incrementally.
                    )
                    qa_report = qa_acc.finalize(
                        video_id=analysis_id,
                        metadata=metadata,
                        config=self.app_config,
                        decode_failures=stream.stats.decode_failures,
                        landmark_coverage=to_landmark_coverage_stats(extraction),
                    )
                    stages.append(
                        ProcessingStageStatus(
                            stage="extract_frames",
                            label="Streaming frames & video metadata",
                            status="completed",
                            duration_ms=stream_ms,
                            detail=f"Streamed {qa_acc.frame_count} frames without full-video RAM buffering.",
                        )
                    )
                    stages.append(
                        ProcessingStageStatus(
                            stage="detect_landmarks",
                            label="Detecting body, iris & hand landmarks",
                            status="completed" if extraction.success else "failed",
                            duration_ms=stream_ms,
                            detail=(
                                f"Subject coverage {extraction.subject_coverage_ratio:.2f}, "
                                f"face {extraction.face_coverage_ratio:.2f}, pose {extraction.pose_coverage_ratio:.2f}."
                            ),
                        )
                    )

            if extraction.frames:
                t_feat0 = time.perf_counter()
                feat_result = extract_behavioral_features(
                    extraction,
                    config=self.app_config,
                    audio_cues=list(audio_cues) or None,
                )
                feat_ms = round((time.perf_counter() - t_feat0) * 1000.0, 2)
                stages.append(
                    ProcessingStageStatus(
                        stage="extract_features",
                        label="Extracting behavioral indicators",
                        status="completed" if feat_result.success else "failed",
                        duration_ms=feat_ms,
                        detail=f"Missing non-exploratory ratio: {feat_result.features.missing_feature_ratio:.2f}.",
                    )
                )
            else:
                stages.append(
                    ProcessingStageStatus(
                        stage="extract_features",
                        label="Extracting behavioral indicators",
                        status="skipped",
                        duration_ms=0.0,
                        detail="No landmark frames available.",
                    )
                )
        finally:
            await upload_file.close()
            shutil.rmtree(req_temp_dir, ignore_errors=True)
            raw_deleted = not req_temp_dir.exists()

        frames = extraction.frames if extraction is not None else []
        modality = _compute_modality_availability(
            frames,
            video_metadata_available=(outcome is not None and outcome.metadata is not None),
            audio_cues=audio_cues,
        )
        behavioral_features = feat_result.features if feat_result is not None else None

        t_ml0 = time.perf_counter()
        model_msg, pred, expl, seq_attr, model_warnings = self._run_model_and_explain(
            analysis_id=analysis_id,
            frames=frames,
            feat_result=feat_result,
            behavioral_features=behavioral_features,
            qa_report=qa_report,
            audio_cues=audio_cues,
        )
        ml_ms = round((time.perf_counter() - t_ml0) * 1000.0, 2)
        stages.append(
            ProcessingStageStatus(
                stage="ml_analysis",
                label="Running available ML & explainability analysis",
                status="completed" if self.model_bundle is not None else "skipped",
                duration_ms=ml_ms,
                detail=model_msg,
            )
        )

        all_warnings: list[str] = []
        if outcome is not None and not outcome.success and outcome.error_message:
            all_warnings.append(outcome.error_message)
        if qa_report is not None:
            all_warnings.extend(qa_report.warnings)
            all_warnings.extend(qa_report.failure_reasons)
        if feat_result is not None:
            all_warnings.extend(feat_result.warnings)
        all_warnings.extend(model_warnings)

        stages.append(
            ProcessingStageStatus(
                stage="generate_results",
                label="Preparing non-diagnostic summary & report",
                status="completed",
                duration_ms=0.1,
                detail=f"Raw temporary media deleted={raw_deleted}.",
            )
        )

        result = ScreeningAnalysisResult(
            analysis_id=analysis_id,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            input_type="video_upload",
            source_filename=raw_name,
            model_loaded=self.model_bundle is not None,
            model_version=self.model_bundle.metadata.model_version if self.model_bundle else None,
            model_status_message=model_msg,
            video_metadata=outcome.metadata if outcome is not None else None,
            qa_report=qa_report,
            modality_availability=modality,
            behavioral_features=behavioral_features,
            prediction=pred,
            explanation=expl,
            sequence_attribution=seq_attr,
            processing_stages=stages,
            warnings=list(dict.fromkeys(all_warnings)),
            privacy=PrivacyAudit(
                ephemeral_processing_only=True,
                raw_media_deleted=raw_deleted,
                persistent_media_stored=False,
            ),
            disclaimer=self.app_config.inference.disclaimer,
        )
        self._cache_result(result, user_id=user_id)
        return result

    def analyze_skeleton_payload(
        self,
        request: SkeletonAnalysisRequest,
        *,
        user_id: str | None = None,
    ) -> ScreeningAnalysisResult:
        """Analyze a pre-extracted skeleton/landmark JSON sequence in memory (no disk media)."""
        raw_sample_id = request.sample_id.strip() if request.sample_id else ""
        analysis_id = (
            raw_sample_id
            if (raw_sample_id and _SAFE_ANALYSIS_ID_RE.match(raw_sample_id))
            else uuid.uuid4().hex[:12]
        )
        safe_source_name = (
            "synthetic_verification_sequence.json"
            if raw_sample_id.startswith("synth-")
            else (sanitize_filename(raw_sample_id) if raw_sample_id else "skeleton_sequence.json")
        )
        lm_cfg = self.app_config.landmarks

        t0 = time.perf_counter()
        frames = list(request.frames)
        if request.normalize_input and any(not f.normalized for f in frames):
            harmonized: list[FrameLandmarks] = []
            for f in frames:
                if f.upper_body is None and f.pose_landmarks:
                    ub = harmonize_upper_body(
                        f.pose_landmarks,
                        source_format=request.source_format,
                        min_visibility=lm_cfg.min_landmark_visibility,
                    )
                    pose_det = ub is not None and ub.valid_joint_ratio > 0.0
                    harmonized.append(
                        f.model_copy(
                            update={
                                "upper_body": ub,
                                "pose_detected": pose_det,
                                "subject_detected": pose_det or f.face_detected,
                            }
                        )
                    )
                else:
                    harmonized.append(f)
            interp = interpolate_missing_landmarks(
                harmonized, max_gap_frames=lm_cfg.max_interpolation_gap_frames
            )
            norm = normalize_landmark_sequence(interp, eps=lm_cfg.normalization_eps)
            frames = smooth_landmark_sequence(
                norm,
                method=lm_cfg.smoothing_method,
                alpha=lm_cfg.smoothing_alpha,
                window=lm_cfg.smoothing_window_frames,
            )

        feat_result = extract_behavioral_features_from_frames(
            frames=frames,
            video_id=analysis_id,
            config=self.app_config,
            audio_cues=list(request.audio_cues) or None,
        )
        feat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        modality = _compute_modality_availability(
            frames,
            video_metadata_available=False,
            audio_cues=request.audio_cues,
        )

        t_ml = time.perf_counter()
        model_msg, pred, expl, seq_attr, model_warnings = self._run_model_and_explain(
            analysis_id=analysis_id,
            frames=frames,
            feat_result=feat_result,
            behavioral_features=feat_result.features,
            qa_report=None,
            audio_cues=request.audio_cues,
        )
        ml_ms = round((time.perf_counter() - t_ml) * 1000.0, 2)

        all_warnings = list(feat_result.warnings) + list(model_warnings)
        if pred is not None and pred.indicator_tier == "insufficient_quality":
            all_warnings.append(
                "Skeleton input gated as insufficient_quality due to missing modalities or excessive missing indicators."
            )

        stages = [
            ProcessingStageStatus(
                stage="extract_features",
                label="Normalizing skeleton & computing behavioral indicators",
                status="completed" if feat_result.success else "failed",
                duration_ms=feat_ms,
                detail=f"Analyzed {len(frames)} skeleton frames ({request.source_format}).",
            ),
            ProcessingStageStatus(
                stage="ml_analysis",
                label="Running available ML & explainability analysis",
                status="completed" if self.model_bundle is not None else "skipped",
                duration_ms=ml_ms,
                detail=model_msg,
            ),
        ]

        result = ScreeningAnalysisResult(
            analysis_id=analysis_id,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            input_type="skeleton_json",
            source_filename=safe_source_name,
            model_loaded=self.model_bundle is not None,
            model_version=self.model_bundle.metadata.model_version if self.model_bundle else None,
            model_status_message=model_msg,
            video_metadata=None,
            qa_report=None,
            modality_availability=modality,
            behavioral_features=feat_result.features,
            prediction=pred,
            explanation=expl,
            sequence_attribution=seq_attr,
            processing_stages=stages,
            warnings=list(dict.fromkeys(all_warnings)),
            privacy=PrivacyAudit(
                ephemeral_processing_only=True,
                raw_media_deleted=True,
                persistent_media_stored=False,
                note="Skeleton JSON payload processed strictly in memory; zero files written to disk.",
            ),
            disclaimer=self.app_config.inference.disclaimer,
        )
        self._cache_result(result, user_id=user_id)
        return result
