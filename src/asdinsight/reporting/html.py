"""Self-contained HTML rendering for ASDInsight non-diagnostic screening-support reports."""

from __future__ import annotations

import html
from collections.abc import Mapping

from asdinsight.schemas import ScreeningAnalysisResult


def _fmt_float(val: float | None, precision: int = 3) -> str:
    if val is None:
        return "Unavailable"
    return f"{val:.{precision}f}"


def _format_label(name: str) -> str:
    return name.replace("__", " — ").replace("_", " ").title()


def _render_domain_table(
    title: str,
    values: Mapping[str, float | None],
    *,
    note: str | None = None,
) -> str:
    rows_html = []
    for key in sorted(values.keys()):
        val_str = _fmt_float(values[key])
        rows_html.append(
            f"<tr><td>{html.escape(_format_label(key))}</td>"
            f"<td class='num'>{html.escape(val_str)}</td></tr>"
        )
    if not rows_html:
        rows_html.append("<tr><td colspan='2' class='muted'>No indicators measured.</td></tr>")

    note_html = f"<p class='domain-note'>{html.escape(note)}</p>" if note else ""
    return (
        f"<section class='card'>"
        f"<h3>{html.escape(title)}</h3>"
        f"{note_html}"
        f"<table><thead><tr><th>Indicator</th><th class='num'>Value</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
        f"</section>"
    )


def generate_screening_report_html(result: ScreeningAnalysisResult) -> str:
    """Render a standalone, print-friendly non-diagnostic HTML screening-support report."""
    tier_label = (
        result.prediction.indicator_tier.replace("_", " ").upper()
        if result.prediction is not None
        else ("MODEL NOT LOADED" if not result.model_loaded else "NOT SCORED")
    )
    score_str = (
        f"{result.prediction.screening_score:.3f}"
        if (result.prediction is not None and result.prediction.screening_score is not None)
        else "Not Computed"
    )
    conf_str = (
        f"{result.prediction.confidence:.3f}"
        if result.prediction is not None
        else "N/A"
    )

    qa_html = "<p class='muted'>No raw video metadata (pre-extracted skeleton JSON input).</p>"
    if result.qa_report is not None:
        qa = result.qa_report
        meta_bits = []
        if result.video_metadata is not None:
            vm = result.video_metadata
            meta_bits.append(
                f"Resolution: {vm.width}x{vm.height} | Native FPS: {vm.fps:.1f} | "
                f"Duration: {vm.duration_sec:.1f}s | Sampled Frames: {vm.sampled_frame_count}"
            )
        meta_bits.append(
            f"Coverage — Subject: {qa.subject_coverage_ratio:.2f}, "
            f"Face: {qa.face_coverage_ratio:.2f}, Pose: {qa.pose_coverage_ratio:.2f}"
        )
        if qa.brightness_mean is not None or qa.blur_score is not None:
            meta_bits.append(
                f"Brightness: {_fmt_float(qa.brightness_mean, 1)} | "
                f"Blur Variance: {_fmt_float(qa.blur_score, 1)}"
            )
        qa_html = (
            f"<p><strong>QA Status:</strong> {html.escape(qa.status.upper())} "
            f"(passed={qa.passed})</p>"
            + "".join(f"<p>{html.escape(line)}</p>" for line in meta_bits)
        )
        if qa.failure_reasons:
            qa_html += (
                "<p><strong>QA Failures:</strong> "
                + "; ".join(html.escape(r) for r in qa.failure_reasons)
                + "</p>"
            )

    missing_str = (
        ", ".join(result.modality_availability.missing_modalities)
        if result.modality_availability.missing_modalities
        else "None"
    )

    domains_html = "<p class='muted'>Behavioral indicators were not extracted.</p>"
    if result.behavioral_features is not None:
        bf = result.behavioral_features
        domains_html = (
            f"<p><strong>Frames Analyzed:</strong> {bf.num_frames_analyzed} | "
            f"<strong>Valid Frame Ratio:</strong> {bf.valid_frame_ratio:.2f} | "
            f"<strong>Missing Feature Ratio:</strong> {bf.missing_feature_ratio:.2f}</p>"
            "<div class='grid'>"
            + _render_domain_table("Gaze & Head Orientation", bf.gaze_head)
            + _render_domain_table("Repetitive Movement", bf.motor_repetitive)
            + _render_domain_table("Posture & Gestures", bf.posture_gesture)
            + _render_domain_table(
                "Response to Name (Conditional)",
                bf.response_to_name,
                note="Requires explicit audio name-call onset cues (unmeasured when absent).",
            )
            + _render_domain_table(
                "Facial Affect (Exploratory Only)",
                bf.facial_affect,
                note="Explicitly marked exploratory and excluded from ML indicator scoring.",
            )
            + "</div>"
        )

    expl_html = "<p class='muted'>No model explanation generated (model unavailable or insufficient signal quality).</p>"
    if result.explanation is not None:
        ex = result.explanation
        factors = list(ex.top_positive_factors) + list(ex.top_negative_factors)
        factor_rows = "".join(
            f"<tr><td>{html.escape(_format_label(f.feature_name))}</td>"
            f"<td>{html.escape(f.domain)}</td>"
            f"<td class='num'>{html.escape(_fmt_float(f.feature_value))}</td>"
            f"<td class='num'>{f.shap_value:+.4f}</td>"
            f"<td>{html.escape(f.human_readable_summary)}</td></tr>"
            for f in factors
        )
        expl_html = (
            f"<p>{html.escape(ex.narrative_summary)}</p>"
            f"<p class='muted'>Base Value: {ex.base_value:.4f} | Predicted Score: {ex.predicted_score:.4f} | "
            f"SHAP Additivity Delta: {ex.shap_sum_check_delta:.6f}</p>"
            f"<table><thead><tr><th>Feature</th><th>Domain</th><th class='num'>Value</th>"
            f"<th class='num'>SHAP</th><th>Summary</th></tr></thead>"
            f"<tbody>{factor_rows}</tbody></table>"
        )
    elif result.sequence_attribution is not None:
        sa = result.sequence_attribution
        joint_rows = "".join(
            f"<tr><td>{html.escape(_format_label(j))}</td><td class='num'>{v:.4f}</td></tr>"
            for j, v in sa.top_joints.items()
        )
        expl_html = (
            f"<p><strong>Model:</strong> {html.escape(sa.model_name)} | "
            f"<strong>Sanity Check:</strong> {'PASSED' if sa.sanity_check_passed else 'FAILED'} "
            f"({html.escape(sa.sanity_check_details)})</p>"
            f"<table><thead><tr><th>Upper-Body Joint</th><th class='num'>Mean Saliency</th></tr></thead>"
            f"<tbody>{joint_rows}</tbody></table>"
        )

    warnings_list = list(result.warnings)
    if result.prediction is not None:
        warnings_list.extend(result.prediction.ood_warnings)
    dedup_warnings = list(dict.fromkeys(warnings_list))
    warnings_html = (
        "<ul>" + "".join(f"<li>{html.escape(w)}</li>" for w in dedup_warnings) + "</ul>"
        if dedup_warnings
        else "<p class='muted'>No warnings reported.</p>"
    )

    is_unverified_client = result.report_provenance == "client_supplied_unverified"
    provenance_banner = (
        "<div class='banner' style='background:#fdf2f2;border-color:#b33a3a;border-left-color:#b33a3a;'>"
        "<strong>UNVERIFIED CLIENT-SUPPLIED REPORT:</strong> This report was rendered from a "
        "client-submitted JSON payload and was <strong>not</strong> retrieved from a server-verified "
        "analysis record. Scores, warnings, and privacy fields have not been verified by the server."
        "</div>"
        if is_unverified_client
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ASDInsight Screening-Support Report — {html.escape(result.analysis_id)}</title>
  <style>
    body {{ font-family: "Segoe UI", Arial, sans-serif; color: #162432; margin: 24px auto; max-width: 980px; line-height: 1.5; background: #f7f9fb; padding: 0 16px; }}
    .banner {{ background: #fff6e5; border: 1px solid #d9822b; border-left: 6px solid #d9822b; border-radius: 8px; padding: 14px 18px; margin-bottom: 20px; }}
    .card {{ background: #ffffff; border: 1px solid #d8e1e8; border-radius: 10px; padding: 16px 20px; margin-bottom: 16px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }}
    h1, h2, h3 {{ margin-top: 0; color: #102a43; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.92rem; }}
    th, td {{ border-bottom: 1px solid #e6edf2; padding: 6px 8px; text-align: left; }}
    th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .muted {{ color: #5c7080; font-size: 0.92rem; }}
    .domain-note {{ color: #5c7080; font-size: 0.85rem; margin: -6px 0 8px; }}
    .privacy {{ background: #ebf8f5; border: 1px solid #0f766e; border-radius: 8px; padding: 10px 14px; margin-bottom: 16px; font-size: 0.92rem; }}
    @media print {{ body {{ background: #ffffff; margin: 0; }} .card {{ break-inside: avoid; }} }}
  </style>
</head>
<body>
  <header class="card">
    <h1>ASDInsight Behavioral Screening-Support Report</h1>
    <p class="muted">Analysis ID: <code>{html.escape(result.analysis_id)}</code> | Generated (UTC): {html.escape(result.created_at_utc)} | Input Type: {html.escape(result.input_type)} | Provenance: {html.escape(result.report_provenance)}</p>
  </header>

  {provenance_banner}

  <div class="banner">
    <strong>IMPORTANT NON-DIAGNOSTIC NOTICE:</strong> {html.escape(result.disclaimer)}
  </div>

  <div class="privacy">
    <strong>Privacy Verification:</strong> Ephemeral processing only={result.privacy.ephemeral_processing_only} | Raw media deleted={result.privacy.raw_media_deleted} | Persistent media stored={result.privacy.persistent_media_stored}. {html.escape(result.privacy.note)}
  </div>

  <section class="card">
    <h2>1. Screening Indicator & Model Status</h2>
    <p><strong>Indicator Tier:</strong> {html.escape(tier_label)} | <strong>Score:</strong> {html.escape(score_str)} | <strong>Confidence:</strong> {html.escape(conf_str)}</p>
    <p><strong>Model Status:</strong> {html.escape(result.model_status_message)} (loaded={result.model_loaded}, version={html.escape(result.model_version or 'N/A')})</p>
    <p><strong>Missing Modalities:</strong> {html.escape(missing_str)}</p>
  </section>

  <section class="card">
    <h2>2. Signal Quality & Input Coverage</h2>
    {qa_html}
  </section>

  <section class="card">
    <h2>3. Behavioral Indicator Breakdown</h2>
    {domains_html}
  </section>

  <section class="card">
    <h2>4. Explainability & Attribution Summary</h2>
    {expl_html}
  </section>

  <section class="card">
    <h2>5. Warnings & Quality Flags</h2>
    {warnings_html}
  </section>
</body>
</html>
"""
