"""Downloadable ReportLab + Matplotlib PDF screening-support report generator."""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from asdinsight.schemas import ScreeningAnalysisResult


def _esc(val: object) -> str:
    """Escape dynamic text for safe insertion inside ReportLab Paragraph XML markup."""
    return _xml_escape(str(val), entities={'"': "&quot;", "'": "&apos;"})


def _fmt_val(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "Unavailable"
    return f"{val:.{digits}f}"


def _clean_label(name: str) -> str:
    return name.replace("__", ": ").replace("_", " ").title()


def _render_explanation_chart_png(
    result: ScreeningAnalysisResult, *, dpi: int = 150
) -> BytesIO | None:
    """Render a compact in-memory matplotlib PNG visualizing SHAP or joint saliency."""
    labels: list[str] = []
    values: list[float] = []
    title = ""
    x_label = ""

    if result.explanation is not None:
        combined = list(result.explanation.top_positive_factors) + list(
            result.explanation.top_negative_factors
        )
        if not combined:
            return None
        combined_sorted = sorted(combined, key=lambda c: abs(c.shap_value))[-8:]
        labels = [_clean_label(c.feature_name)[:42] for c in combined_sorted]
        values = [float(c.shap_value) for c in combined_sorted]
        title = "Top Local SHAP Indicator Contributions"
        x_label = "SHAP Contribution to Screening Score"
    elif result.sequence_attribution is not None and result.sequence_attribution.top_joints:
        items = sorted(
            result.sequence_attribution.top_joints.items(),
            key=lambda kv: kv[1],
        )[-9:]
        labels = [_clean_label(k) for k, _ in items]
        values = [float(v) for _, v in items]
        title = "Mean Upper-Body Joint Saliency"
        x_label = "Normalized Attribution"
    else:
        return None

    fig = Figure(figsize=(6.4, max(2.2, 0.36 * len(labels) + 0.9)), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    bar_colors = [
        "#c05621" if v > 0 else "#2b6cb0"
        for v in values
    ] if result.explanation is not None else ["#0f766e"] * len(values)
    y_pos = list(range(len(labels)))
    ax.barh(y_pos, values, color=bar_colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0.0, color="#4a5568", linewidth=0.8)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    ax.set_xlabel(x_label, fontsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    return buf


def _build_domain_rows(
    domain_title: str,
    mapping: Mapping[str, float | None],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for k in sorted(mapping.keys()):
        rows.append([domain_title, _clean_label(k), _fmt_val(mapping[k])])
    return rows


def generate_screening_report_pdf(
    result: ScreeningAnalysisResult,
    output_path: Path | str | None = None,
    *,
    chart_dpi: int = 150,
) -> bytes:
    """Generate a non-diagnostic PDF screening-support report and optionally write to disk."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"ASDInsight Screening Support Report ({result.analysis_id})",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ASDTitle",
        parent=styles["Heading1"],
        fontSize=15,
        textColor=colors.HexColor("#102A43"),
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "ASDH2",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#102A43"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "ASDBody",
        parent=styles["BodyText"],
        fontSize=9.2,
        leading=13,
        textColor=colors.HexColor("#1F2933"),
    )
    disclaimer_style = ParagraphStyle(
        "ASDDisclaimer",
        parent=body_style,
        fontSize=9.0,
        leading=12.5,
        textColor=colors.HexColor("#5C2800"),
    )

    story: list[object] = [
        Paragraph("ASDInsight Behavioral Screening-Support Report", title_style),
        Paragraph(
            f"Analysis ID: {_esc(result.analysis_id)} | UTC: {_esc(result.created_at_utc)} | "
            f"Input: {_esc(result.input_type)} | Provenance: {_esc(result.report_provenance)}",
            body_style,
        ),
        Spacer(1, 8),
    ]

    if result.report_provenance == "client_supplied_unverified":
        unverified_tbl = Table(
            [
                [
                    Paragraph(
                        "<b>UNVERIFIED CLIENT-SUPPLIED REPORT:</b> Rendered from a client-submitted "
                        "JSON payload, not a server-verified analysis record. Scores, warnings, "
                        "and privacy fields were not verified by the server.",
                        disclaimer_style,
                    )
                ]
            ],
            colWidths=[7.2 * inch],
        )
        unverified_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FDF2F2")),
                    ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#B33A3A")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.extend([unverified_tbl, Spacer(1, 6)])

    # Prominent Non-Diagnostic Banner
    disclaimer_tbl = Table(
        [[Paragraph(f"<b>NON-DIAGNOSTIC NOTICE:</b> {_esc(result.disclaimer)}", disclaimer_style)]],
        colWidths=[7.2 * inch],
    )
    disclaimer_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF6E5")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#D9822B")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([disclaimer_tbl, Spacer(1, 8)])

    # Privacy Verification Banner
    story.append(
        Paragraph(
            f"<b>Privacy Audit:</b> Ephemeral processing only={_esc(result.privacy.ephemeral_processing_only)}, "
            f"Raw media deleted={_esc(result.privacy.raw_media_deleted)}, "
            f"Persistent storage={_esc(result.privacy.persistent_media_stored)}. {_esc(result.privacy.note)}",
            body_style,
        )
    )
    story.append(Spacer(1, 6))

    # 1. Screening Summary
    story.append(Paragraph("1. Screening Indicator Summary", h2_style))
    tier_text = (
        result.prediction.indicator_tier.replace("_", " ").upper()
        if result.prediction is not None
        else ("MODEL NOT LOADED" if not result.model_loaded else "NOT COMPUTED")
    )
    score_text = (
        f"{result.prediction.screening_score:.3f}"
        if (result.prediction is not None and result.prediction.screening_score is not None)
        else "Not Computed"
    )
    conf_text = f"{result.prediction.confidence:.3f}" if result.prediction is not None else "N/A"
    missing_mods = ", ".join(result.modality_availability.missing_modalities) or "None"
    summary_rows = [
        ["Indicator Tier", tier_text, "Screening Score", score_text],
        ["Model Loaded", str(result.model_loaded), "Model Version", result.model_version or "N/A"],
        ["Confidence", conf_text, "Missing Modalities", missing_mods],
    ]
    summary_tbl = Table(summary_rows, colWidths=[1.4 * inch, 2.2 * inch, 1.4 * inch, 2.2 * inch])
    summary_tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD2D9")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F8")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F0F4F8")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([summary_tbl, Spacer(1, 4)])
    story.append(Paragraph(f"<i>Status Note:</i> {_esc(result.model_status_message)}", body_style))

    # 2. Signal Quality & Input Metadata
    story.append(Paragraph("2. Signal Quality & Coverage", h2_style))
    if result.qa_report is not None:
        qa = result.qa_report
        qa_line = (
            f"QA Status: <b>{_esc(qa.status.upper())}</b> (passed={_esc(qa.passed)}) | "
            f"Subject coverage: {qa.subject_coverage_ratio:.2f} | "
            f"Face coverage: {qa.face_coverage_ratio:.2f} | "
            f"Pose coverage: {qa.pose_coverage_ratio:.2f}"
        )
        story.append(Paragraph(qa_line, body_style))
        if result.video_metadata is not None:
            vm = result.video_metadata
            story.append(
                Paragraph(
                    f"Video technical specs: {vm.width}x{vm.height} @ {vm.fps:.1f} FPS | "
                    f"Duration: {vm.duration_sec:.1f}s | Sampled frames: {vm.sampled_frame_count} | "
                    f"Brightness: {_fmt_val(qa.brightness_mean, 1)} | Blur var: {_fmt_val(qa.blur_score, 1)}",
                    body_style,
                )
            )
        if qa.failure_reasons:
            escaped_failures = "; ".join(_esc(r) for r in qa.failure_reasons)
            story.append(
                Paragraph(
                    f"<b>QA Failures:</b> {escaped_failures}",
                    body_style,
                )
            )
    else:
        story.append(
            Paragraph(
                "Input provided as pre-extracted skeleton landmarks (video QA skipped; missing-modality gating active).",
                body_style,
            )
        )

    # 3. Behavioral Indicators Table
    story.append(Paragraph("3. Quantitative Behavioral Indicators", h2_style))
    if result.behavioral_features is not None:
        bf = result.behavioral_features
        story.append(
            Paragraph(
                f"Frames analyzed: {bf.num_frames_analyzed} | Valid frame ratio: {bf.valid_frame_ratio:.2f} | "
                f"Model-scoring missing ratio: {bf.missing_feature_ratio:.2f}",
                body_style,
            )
        )
        ind_rows: list[list[str]] = [["Domain", "Behavioral Indicator", "Value"]]
        ind_rows.extend(_build_domain_rows("Gaze & Head", bf.gaze_head))
        ind_rows.extend(_build_domain_rows("Repetitive Movement", bf.motor_repetitive))
        ind_rows.extend(_build_domain_rows("Posture & Gesture", bf.posture_gesture))
        ind_rows.extend(_build_domain_rows("Response to Name (Cond.)", bf.response_to_name))
        ind_rows.extend(_build_domain_rows("Facial Affect (Exploratory)", bf.facial_affect))

        ind_tbl = Table(ind_rows, colWidths=[1.8 * inch, 4.1 * inch, 1.3 * inch], repeatRows=1)
        ind_tbl.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102A43")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D9E2EC")),
                    ("ALIGN", (2, 1), (2, -1), "RIGHT"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.extend([Spacer(1, 4), ind_tbl])
    else:
        story.append(Paragraph("Behavioral indicators could not be computed for this input.", body_style))

    # 4. Explainability Section
    story.append(Paragraph("4. Model Explainability Summary", h2_style))
    if result.explanation is not None:
        ex = result.explanation
        story.append(Paragraph(_esc(ex.narrative_summary), body_style))
        story.append(
            Paragraph(
                f"Baseline score: {ex.base_value:.4f} | Predicted score: {ex.predicted_score:.4f} | "
                f"SHAP additivity error: {ex.shap_sum_check_delta:.6f}",
                body_style,
            )
        )
    elif result.sequence_attribution is not None:
        sa = result.sequence_attribution
        story.append(
            Paragraph(
                f"Sequence model: {_esc(sa.model_name)} | Sanity check: "
                f"{'PASSED' if sa.sanity_check_passed else 'FAILED'} ({_esc(sa.sanity_check_details)})",
                body_style,
            )
        )
    else:
        story.append(
            Paragraph(
                "No model attributions available (no trained model loaded or signal quality below scoring threshold).",
                body_style,
            )
        )

    chart_png = _render_explanation_chart_png(result, dpi=chart_dpi)
    if chart_png is not None:
        story.extend([Spacer(1, 6), Image(chart_png, width=6.2 * inch, height=2.5 * inch)])

    # 5. Warnings & Caveats
    all_warnings = list(result.warnings)
    if result.prediction is not None:
        all_warnings.extend(result.prediction.ood_warnings)
    dedup_warnings = list(dict.fromkeys(all_warnings))
    story.append(Paragraph("5. Warnings, Limitations & Clinical Guidance", h2_style))
    if dedup_warnings:
        for w in dedup_warnings:
            story.append(Paragraph(f"- {_esc(w)}", body_style))
    else:
        story.append(Paragraph("No pipeline warnings raised.", body_style))

    story.extend(
        [
            Spacer(1, 6),
            Paragraph(
                "Recommended next step: Share quantitative observations with a qualified pediatric "
                "specialist or developmental clinician for validated clinical assessment.",
                body_style,
            ),
        ]
    )

    doc.build(story)
    pdf_bytes = buf.getvalue()
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(pdf_bytes)
    return pdf_bytes
