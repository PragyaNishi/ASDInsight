"""Privacy-first Phase 5 orchestration service for video/skeleton analysis and reporting."""

from __future__ import annotations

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
from asdinsight.data.registry import DATASET_LIMITS_REGISTRY
from asdinsight.features.pipeline import (
    extract_behavioral_features,
    extract_behavioral_features_from_frames,
)
from asdinsight.landmarks.backend import LandmarkDetectorBackend
from asdinsight.landmarks.extractor import (
    extract_landmarks_from_frames,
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
from asdinsight.models.temporal import frames_to_pose_tensor
from asdinsight.models.trainer import (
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
    ScreeningAnalysisResult,
    SequenceAttributionSummary,
    SkeletonAnalysisRequest,
    UserSessionResponse,
    VideoQualityCheckResponse,
)
from asdinsight.video.loader import load_video
from asdinsight.video.quality import assess_frames_quality, assess_video_quality
from asdinsight.web.store import AuthenticationError, LocalStateStore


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
        backend_factory: Callable[[], LandmarkDetectorBackend] | None = None,
        max_cached_results: int = 128,
        auto_load_bundle: bool = True,
        db_path: Path | str | None = None,
    ) -> None:
        self.app_config = app_config or load_app_config()
        self.training_config = training_config or load_training_config()
        self.backend_factory = backend_factory
        self.max_cached_results = max(1, max_cached_results)
        self.temp_root = _resolve_path(self.app_config.app.temp_dir)
        self.temp_root.mkdir(parents=True, exist_ok=True)
        resolved_db = Path(db_path) if db_path is not None else (self.temp_root / "asdinsight_state.sqlite3")
        self.store = LocalStateStore(resolved_db)
        self._results_cache: OrderedDict[str, ScreeningAnalysisResult] = OrderedDict()

        self.model_bundle: ModelBundle | None = model_bundle
        if self.model_bundle is None and auto_load_bundle:
            bundle_dir = _resolve_path(self.app_config.inference.model_bundle_dir)
            if (bundle_dir / "model_bundle.joblib").exists():
                self.model_bundle = load_model_bundle(bundle_dir)

    def purge_expired_temp_files(self) -> int:
        """Remove any leftover temp entries exceeding app.temp_file_ttl_hours."""
        if not self.temp_root.exists():
            return 0
        ttl_sec = float(self.app_config.app.temp_file_ttl_hours) * 3600.0
        now = time.time()
        removed = 0
        db_name = self.store.db_path.name
        for entry in list(self.temp_root.iterdir()):
            if entry.name.startswith(db_name):
                continue
            try:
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
        return self._results_cache.get(analysis_id)

    def get_authorized_result(
        self, analysis_id: str, *, requesting_user_id: str | None
    ) -> ScreeningAnalysisResult | None:
        """Retrieve a report from SQLite (enforcing user ownership) or anonymous cache."""
        stored = self.store.get_analysis_with_owner(analysis_id)
        if stored is not None:
            owner_id, result = stored
            if owner_id is not None:
                if requesting_user_id is None:
                    raise AuthenticationError(
                        "Authentication required to access this saved analysis report.",
                        status_code=401,
                    )
                if requesting_user_id != owner_id:
                    raise AuthenticationError(
                        "You do not have permission to access another user's report.",
                        status_code=403,
                    )
            return result
        return self._results_cache.get(analysis_id)

    def _cache_result(
        self, result: ScreeningAnalysisResult, *, user_id: str | None = None
    ) -> None:
        self._results_cache[result.analysis_id] = result
        self._results_cache.move_to_end(result.analysis_id)
        while len(self._results_cache) > self.max_cached_results:
            self._results_cache.popitem(last=False)
        if user_id is not None:
            self.store.save_analysis(result, user_id=user_id)

    def get_dataset_inventory(self) -> list[DatasetInfoSummary]:
        """Inspect real local raw dataset availability alongside documented cohort boundaries."""
        raw_root = _resolve_path(self.training_config.datasets.raw_data_dir)
        specs: list[tuple[DatasetSourceName, str, str, str, str, str]] = [
            (
                "MMASD",
                "mmasd",
                "MMASD (Multimodal ASD Dataset)",
                "Activity & motor behavior research across 32 subjects and 11 structured activities.",
                "2D OpenPose & ROMP skeleton coordinate sequences.",
                "Activity labels (11 classes); no external TD screening controls locally.",
            ),
            (
                "DREAM",
                "dream",
                "DREAM Dataset",
                "Longitudinal robot-enhanced vs human therapy interactions across 61 children with ASD.",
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
            item_count = 0
            if folder_path.is_dir():
                try:
                    item_count = sum(1 for _ in folder_path.iterdir())
                except OSError:
                    item_count = 0
            available = item_count > 0
            if not available:
                status = "not_present_locally"
            elif source in ("ChildPlay_Gaze", "SSBD"):
                status = "partial_metadata_only"
            else:
                status = "integrated"

            inventory.append(
                DatasetInfoSummary(
                    source=source,
                    display_name=title,
                    available_on_disk=available,
                    local_item_count=item_count,
                    integration_status=status,  # type: ignore[arg-type]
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
        model_detail = (
            f"Loaded ModelBundle '{self.model_bundle.metadata.model_name}' "
            f"(version {self.model_bundle.metadata.model_version})."
            if self.model_bundle is not None
            else (
                "No calibrated ASD-vs-TD screening ModelBundle exists under artifacts/models/latest/. "
                "OpenCV QA, MediaPipe landmarks, and behavioral indicators execute live; ML risk scoring "
                "remains honestly disabled until a validated bundle is supplied."
            )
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
        raw_name = Path(upload_file.filename or "upload.mp4").name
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
            t_frame0 = time.perf_counter()
            outcome = load_video(
                path=temp_video_path,
                config=self.app_config,
                video_id=analysis_id,
                sample_frames=True,
            )
            frame_ms = round((time.perf_counter() - t_frame0) * 1000.0, 2)

            if not outcome.success or outcome.metadata is None or outcome.sampling is None:
                stages.append(
                    ProcessingStageStatus(
                        stage="extract_frames",
                        label="Extracting frames & video metadata",
                        status="failed",
                        duration_ms=frame_ms,
                        detail=outcome.error_message or "Video decoding failed.",
                    )
                )
                _, qa_report = assess_video_quality(
                    path=temp_video_path, config=self.app_config, video_id=analysis_id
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
                    error_code=outcome.error_code or "video_ingestion_failed",
                    error_message=outcome.error_message or "Video could not be ingested.",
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
                stages.append(
                    ProcessingStageStatus(
                        stage="extract_frames",
                        label="Extracting frames & video metadata",
                        status="completed",
                        duration_ms=frame_ms,
                        detail=f"Sampled {len(outcome.sampling.frames)} frames.",
                    )
                )

                t_lm0 = time.perf_counter()
                backend = self.backend_factory() if self.backend_factory is not None else None
                try:
                    extraction = extract_landmarks_from_frames(
                        frames=outcome.sampling.frames,
                        video_id=analysis_id,
                        config=self.app_config,
                        backend=backend,
                    )
                finally:
                    if backend is not None and hasattr(backend, "close"):
                        backend.close()
                lm_ms = round((time.perf_counter() - t_lm0) * 1000.0, 2)
                stages.append(
                    ProcessingStageStatus(
                        stage="detect_landmarks",
                        label="Detecting body, iris & hand landmarks",
                        status="completed" if extraction.success else "failed",
                        duration_ms=lm_ms,
                        detail=(
                            f"Subject coverage {extraction.subject_coverage_ratio:.2f}, "
                            f"face {extraction.face_coverage_ratio:.2f}, pose {extraction.pose_coverage_ratio:.2f}."
                        ),
                    )
                )

                qa_report = assess_frames_quality(
                    video_id=analysis_id,
                    metadata=outcome.metadata,
                    frames=outcome.sampling.frames,
                    config=self.app_config,
                    decode_failures=outcome.sampling.decode_failures,
                    landmark_coverage=to_landmark_coverage_stats(extraction),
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
        analysis_id = request.sample_id or uuid.uuid4().hex[:12]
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
            source_filename=request.sample_id or "skeleton_sequence.json",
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
