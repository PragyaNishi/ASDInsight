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
from asdinsight.features.pipeline import (
    extract_behavioral_features,
    extract_behavioral_features_from_frames,
)
from asdinsight.landmarks.backend import LandmarkDetectorBackend
from asdinsight.landmarks.extractor import extract_landmarks_from_video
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
    ExplanationReport,
    FrameLandmarks,
    ModalityAvailability,
    NormalizedSampleRecord,
    Prediction,
    PrivacyAudit,
    QAReport,
    ScreeningAnalysisResult,
    SequenceAttributionSummary,
    SkeletonAnalysisRequest,
)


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
    ) -> None:
        self.app_config = app_config or load_app_config()
        self.training_config = training_config or load_training_config()
        self.backend_factory = backend_factory
        self.max_cached_results = max(1, max_cached_results)
        self.temp_root = _resolve_path(self.app_config.app.temp_dir)
        self.temp_root.mkdir(parents=True, exist_ok=True)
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
        for entry in list(self.temp_root.iterdir()):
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

    def _cache_result(self, result: ScreeningAnalysisResult) -> None:
        self._results_cache[result.analysis_id] = result
        self._results_cache.move_to_end(result.analysis_id)
        while len(self._results_cache) > self.max_cached_results:
            self._results_cache.popitem(last=False)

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

    async def analyze_video_upload(
        self,
        upload_file: UploadFile,
        *,
        audio_cues: Sequence[AudioCueEvent] = (),
    ) -> ScreeningAnalysisResult:
        """Save upload strictly to a short-lived temp dir, run pipeline, then wipe raw video."""
        self.purge_expired_temp_files()
        raw_name = Path(upload_file.filename or "upload.mp4").name
        ext = Path(raw_name).suffix.lower()
        allowed = {e.lower() for e in self.app_config.video.allowed_extensions}
        if ext not in allowed:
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

        outcome = None
        qa_report = None
        extraction = None
        feat_result = None
        raw_deleted = False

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

            backend = self.backend_factory() if self.backend_factory is not None else None
            try:
                outcome, qa_report, extraction = extract_landmarks_from_video(
                    path=temp_video_path,
                    config=self.app_config,
                    video_id=analysis_id,
                    backend=backend,
                )
            finally:
                if backend is not None and hasattr(backend, "close"):
                    backend.close()
            if extraction.frames:
                feat_result = extract_behavioral_features(
                    extraction,
                    config=self.app_config,
                    audio_cues=list(audio_cues) or None,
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

        model_msg, pred, expl, seq_attr, model_warnings = self._run_model_and_explain(
            analysis_id=analysis_id,
            frames=frames,
            feat_result=feat_result,
            behavioral_features=behavioral_features,
            qa_report=qa_report,
            audio_cues=audio_cues,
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

        result = ScreeningAnalysisResult(
            analysis_id=analysis_id,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            input_type="video_upload",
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
            warnings=list(dict.fromkeys(all_warnings)),
            privacy=PrivacyAudit(
                ephemeral_processing_only=True,
                raw_media_deleted=raw_deleted,
                persistent_media_stored=False,
            ),
            disclaimer=self.app_config.inference.disclaimer,
        )
        self._cache_result(result)
        return result

    def analyze_skeleton_payload(
        self,
        request: SkeletonAnalysisRequest,
    ) -> ScreeningAnalysisResult:
        """Analyze a pre-extracted skeleton/landmark JSON sequence in memory (no disk media)."""
        analysis_id = request.sample_id or uuid.uuid4().hex[:12]
        lm_cfg = self.app_config.landmarks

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
        modality = _compute_modality_availability(
            frames,
            video_metadata_available=False,
            audio_cues=request.audio_cues,
        )

        model_msg, pred, expl, seq_attr, model_warnings = self._run_model_and_explain(
            analysis_id=analysis_id,
            frames=frames,
            feat_result=feat_result,
            behavioral_features=feat_result.features,
            qa_report=None,
            audio_cues=request.audio_cues,
        )

        all_warnings = list(feat_result.warnings) + list(model_warnings)
        if pred is not None and pred.indicator_tier == "insufficient_quality":
            all_warnings.append(
                "Skeleton input gated as insufficient_quality due to missing modalities or excessive missing indicators."
            )

        result = ScreeningAnalysisResult(
            analysis_id=analysis_id,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            input_type="skeleton_json",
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
            warnings=list(dict.fromkeys(all_warnings)),
            privacy=PrivacyAudit(
                ephemeral_processing_only=True,
                raw_media_deleted=True,
                persistent_media_stored=False,
                note="Skeleton JSON payload processed strictly in memory; zero files written to disk.",
            ),
            disclaimer=self.app_config.inference.disclaimer,
        )
        self._cache_result(result)
        return result
