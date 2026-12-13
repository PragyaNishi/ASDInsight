"""FastAPI application factory and Phase 5 API routes for ASDInsight."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from asdinsight.config import AppConfig, TrainingConfig
from asdinsight.reporting.html import generate_screening_report_html
from asdinsight.reporting.pdf import generate_screening_report_pdf
from asdinsight.schemas import (
    NON_DIAGNOSTIC_DISCLAIMER,
    AudioCueEvent,
    HealthResponse,
    ScreeningAnalysisResult,
    SkeletonAnalysisRequest,
)
from asdinsight.web.service import ScreeningPipelineService, UploadValidationError

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#0F766E"/>'
    '<circle cx="32" cy="18" r="6" fill="#F8FAFC"/>'
    '<path d="M18 32c6-4 22-4 28 0M32 24v18M22 50l10-8 10 8" '
    'stroke="#CCFBF1" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
    "</svg>"
)


def _parse_audio_cues_form(raw: str | None) -> list[AudioCueEvent]:
    """Parse optional audio cue timestamps from JSON list or comma-separated seconds."""
    if raw is None or not raw.strip():
        return []
    text = raw.strip()
    if text.startswith("["):
        try:
            loaded = json.loads(text)
            if not isinstance(loaded, list):
                raise ValueError("audio_cues_json must decode to a JSON list.")
            cues: list[AudioCueEvent] = []
            for item in loaded:
                if isinstance(item, (int, float)):
                    cues.append(AudioCueEvent(onset_sec=float(item), source="explicit"))
                elif isinstance(item, dict):
                    cues.append(AudioCueEvent.model_validate(item))
                else:
                    raise ValueError("Each audio cue item must be a number or AudioCueEvent object.")
            return cues
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid audio_cues_json: {exc}") from exc

    cues = []
    for token in text.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        try:
            val = float(cleaned)
            cues.append(AudioCueEvent(onset_sec=val, source="explicit"))
        except (ValidationError, ValueError) as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid audio cue onset timestamp '{cleaned}': {exc}",
            ) from exc
    return cues


def _validate_analysis_id(analysis_id: str) -> str:
    if not _SAFE_ID_RE.match(analysis_id):
        raise HTTPException(status_code=400, detail="Invalid analysis_id format.")
    return analysis_id


def _get_service(request: Request) -> ScreeningPipelineService:
    svc: ScreeningPipelineService = request.app.state.service
    return svc


def create_app(
    service: ScreeningPipelineService | None = None,
    *,
    app_config: AppConfig | None = None,
    training_config: TrainingConfig | None = None,
) -> FastAPI:
    """Create and configure the ASDInsight FastAPI web and screening-support API."""
    resolved_service = service or ScreeningPipelineService(
        app_config=app_config,
        training_config=training_config,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        fastapi_app.state.service.purge_expired_temp_files()
        yield

    application = FastAPI(
        title="ASDInsight — Behavioral Screening-Support API",
        description=(
            "Privacy-first non-diagnostic behavioral indicator screening support and "
            "explainable reporting service."
        ),
        version="0.5.0",
        lifespan=lifespan,
    )
    application.state.service = resolved_service

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(index_path)

    @application.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon() -> Response:
        return Response(content=_FAVICON_SVG, media_type="image/svg+xml")

    @application.get("/api/v1/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        svc = _get_service(request)
        return HealthResponse(
            status="ok",
            app_name=svc.app_config.app.name,
            environment=svc.app_config.app.environment,
            model_loaded=svc.model_bundle is not None,
            model_version=(
                svc.model_bundle.metadata.model_version if svc.model_bundle is not None else None
            ),
            ephemeral_only=True,
            disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
        )

    @application.post("/api/v1/analyze/video", response_model=ScreeningAnalysisResult)
    async def analyze_video(
        request: Request,
        file: UploadFile = File(...),
        audio_cues_json: str | None = Form(default=None),
    ) -> ScreeningAnalysisResult:
        svc = _get_service(request)
        cues = _parse_audio_cues_form(audio_cues_json)
        try:
            return await svc.analyze_video_upload(file, audio_cues=cues)
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @application.post("/api/v1/analyze/skeleton", response_model=ScreeningAnalysisResult)
    async def analyze_skeleton(
        request: Request,
        payload: SkeletonAnalysisRequest,
    ) -> ScreeningAnalysisResult:
        svc = _get_service(request)
        return svc.analyze_skeleton_payload(payload)

    @application.get("/api/v1/reports/{analysis_id}/pdf")
    async def download_report_pdf(request: Request, analysis_id: str) -> Response:
        clean_id = _validate_analysis_id(analysis_id)
        svc = _get_service(request)
        result = svc.get_cached_result(clean_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Analysis '{clean_id}' not found.")
        pdf_bytes = generate_screening_report_pdf(
            result, chart_dpi=svc.app_config.reporting.chart_dpi
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="asdinsight_report_{clean_id}.pdf"'
            },
        )

    @application.get("/api/v1/reports/{analysis_id}/html")
    async def download_report_html(request: Request, analysis_id: str) -> HTMLResponse:
        clean_id = _validate_analysis_id(analysis_id)
        svc = _get_service(request)
        result = svc.get_cached_result(clean_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Analysis '{clean_id}' not found.")
        html_doc = generate_screening_report_html(result)
        return HTMLResponse(
            content=html_doc,
            headers={
                "Content-Disposition": f'attachment; filename="asdinsight_report_{clean_id}.html"'
            },
        )

    @application.get("/api/v1/reports/{analysis_id}/json")
    async def download_report_json(request: Request, analysis_id: str) -> JSONResponse:
        clean_id = _validate_analysis_id(analysis_id)
        svc = _get_service(request)
        result = svc.get_cached_result(clean_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Analysis '{clean_id}' not found.")
        content: dict[str, Any] = result.model_dump(mode="json")
        return JSONResponse(
            content=content,
            headers={
                "Content-Disposition": f'attachment; filename="asdinsight_report_{clean_id}.json"'
            },
        )

    @application.post("/api/v1/reports/pdf")
    async def render_report_pdf(
        request: Request,
        result: ScreeningAnalysisResult,
    ) -> Response:
        svc = _get_service(request)
        clean_id = _validate_analysis_id(result.analysis_id)
        pdf_bytes = generate_screening_report_pdf(
            result, chart_dpi=svc.app_config.reporting.chart_dpi
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="asdinsight_report_{clean_id}.pdf"'
            },
        )

    return application


app = create_app()
