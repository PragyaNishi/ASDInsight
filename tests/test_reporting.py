"""Unit tests for Phase 5 HTML and PDF non-diagnostic screening-support reporting."""

from __future__ import annotations

from pathlib import Path

from asdinsight.reporting import (
    generate_screening_report_html,
    generate_screening_report_pdf,
)
from asdinsight.schemas import (
    NON_DIAGNOSTIC_DISCLAIMER,
    BehavioralFeatures,
    ExplanationReport,
    FeatureContribution,
    ModalityAvailability,
    Prediction,
    PrivacyAudit,
    QACheckResult,
    QAReport,
    ScreeningAnalysisResult,
    SequenceAttributionSummary,
)


def _sample_scored_result() -> ScreeningAnalysisResult:
    return ScreeningAnalysisResult(
        analysis_id="rep_001",
        created_at_utc="2026-12-13T12:00:00+00:00",
        input_type="skeleton_json",
        model_loaded=True,
        model_version="0.4.0-test",
        model_status_message="Scored with tabular model 'random_forest' (non-diagnostic).",
        qa_report=QAReport(
            video_id="rep_001",
            passed=True,
            status="passed",
            checks=[
                QACheckResult(
                    name="blur",
                    passed=True,
                    severity="info",
                    measured_value=95.0,
                    threshold=">=40.0",
                    message="Sharpness acceptable.",
                )
            ],
            brightness_mean=128.0,
            blur_score=95.0,
            subject_coverage_ratio=0.92,
            face_coverage_ratio=0.88,
            pose_coverage_ratio=0.95,
        ),
        modality_availability=ModalityAvailability(
            video_metadata_available=False,
            face_landmarks_available=True,
            iris_landmarks_available=True,
            pose_landmarks_available=True,
            hand_landmarks_available=True,
            audio_cues_available=False,
            missing_modalities=["raw_video", "audio_cues"],
        ),
        behavioral_features=BehavioralFeatures(
            video_id="rep_001",
            schema_version="1.0.0",
            num_frames_analyzed=30,
            valid_frame_ratio=0.95,
            gaze_head={"gaze_cone_ratio": 0.62, "head_yaw_std_deg": 11.4},
            motor_repetitive={"wrist_movement_energy": 0.45, "wrist_spectral_peak_ratio": 0.08},
            posture_gesture={"pointing_count": 2.0, "gesture_rate_per_min": 4.0},
            response_to_name={"cue_available": 0.0, "mean_response_latency_sec": None},
            facial_affect={"mouth_aspect_variance": 0.012},
            missing_feature_ratio=0.10,
            warnings=["No audio-onset cues provided."],
        ),
        prediction=Prediction(
            video_id="rep_001",
            model_version="0.4.0-test",
            feature_schema_version="1.0.0",
            screening_score=0.42,
            indicator_tier="inconclusive",
            confidence=0.18,
            is_calibrated=True,
            ood_warnings=[],
            disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
        ),
        explanation=ExplanationReport(
            video_id="rep_001",
            model_version="0.4.0-test",
            base_value=0.40,
            predicted_score=0.42,
            shap_sum_check_delta=0.0001,
            top_positive_factors=[
                FeatureContribution(
                    feature_name="motor_repetitive__wrist_movement_energy",
                    domain="motor_repetitive",
                    feature_value=0.45,
                    shap_value=0.05,
                    direction="increases_indicator",
                    human_readable_summary="Wrist energy increased score by +0.0500.",
                )
            ],
            top_negative_factors=[
                FeatureContribution(
                    feature_name="gaze_head__gaze_cone_ratio",
                    domain="gaze_head",
                    feature_value=0.62,
                    shap_value=-0.03,
                    direction="decreases_indicator",
                    human_readable_summary="Gaze cone ratio decreased score by -0.0300.",
                )
            ],
            domain_attributions={"motor_repetitive": 0.05, "gaze_head": -0.03},
            narrative_summary="Estimated behavioral indicator score is 0.42 (baseline 0.40).",
            disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
        ),
        warnings=["No audio-onset cues provided."],
        privacy=PrivacyAudit(),
        disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
    )


def test_html_and_pdf_generation_for_scored_and_insufficient_quality(tmp_path: Path) -> None:
    scored = _sample_scored_result()

    html_doc = generate_screening_report_html(scored)
    assert "ASDInsight Behavioral Screening-Support Report" in html_doc
    assert "not a medical or clinical diagnosis" in html_doc.lower()
    assert "Exploratory" in html_doc
    assert "Unavailable" in html_doc  # mean_response_latency_sec is None
    assert "rep_001" in html_doc

    pdf_out = tmp_path / "reports" / "scored.pdf"
    pdf_bytes = generate_screening_report_pdf(scored, output_path=pdf_out)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2500
    assert pdf_out.read_bytes() == pdf_bytes

    # Also test insufficient_quality / no-model / sequence-attribution variants
    seq_variant = scored.model_copy(
        update={
            "analysis_id": "rep_seq_002",
            "explanation": None,
            "sequence_attribution": SequenceAttributionSummary(
                video_id="rep_seq_002",
                model_name="temporal_cnn_gru",
                top_joints={"right_wrist": 0.40, "left_wrist": 0.35, "head": 0.25},
                temporal_saliency=[0.5, 0.5],
                sanity_check_passed=True,
                sanity_check_details="Perturbation finite check passed.",
            ),
            "prediction": Prediction(
                video_id="rep_seq_002",
                model_version="0.4.0-test",
                feature_schema_version="1.0.0",
                screening_score=None,
                indicator_tier="insufficient_quality",
                confidence=0.0,
                ood_warnings=["Missing gaze modality"],
            ),
        }
    )
    seq_pdf = generate_screening_report_pdf(seq_variant)
    assert seq_pdf.startswith(b"%PDF-")
    seq_html = generate_screening_report_html(seq_variant)
    assert "INSUFFICIENT QUALITY" in seq_html
    assert "Not Computed" in seq_html
