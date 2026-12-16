"""FastAPI application factory and Phase 5 API routes for ASDInsight."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from asdinsight.config import AppConfig, TrainingConfig
from asdinsight.reporting.html import generate_screening_report_html
from asdinsight.reporting.pdf import generate_screening_report_pdf
from asdinsight.schemas import (
    NON_DIAGNOSTIC_DISCLAIMER,
    AudioCueEvent,
    AuthLoginRequest,
    AuthRegisterRequest,
    DashboardSummaryResponse,
    DatasetInfoSummary,
    HealthResponse,
    ProfileUpdateRequest,
    ReportHistoryItem,
    ScreeningAnalysisResult,
    SkeletonAnalysisRequest,
    UserSessionResponse,
    VideoQualityCheckResponse,
)
from asdinsight.web.service import ScreeningPipelineService, UploadValidationError
from asdinsight.web.store import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_HOURS,
    AuthenticationError,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#164E56"/>'
    '<circle cx="32" cy="18" r="6" fill="#F7F7F0"/>'
    '<path d="M18 32c6-4 22-4 28 0M32 24v18M22 50l10-8 10 8" '
    'stroke="#DCEBE4" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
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


def _optional_user(request: Request, svc: ScreeningPipelineService) -> UserSessionResponse | None:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return svc.store.get_user_for_token(token)


def _require_user(request: Request, svc: ScreeningPipelineService) -> UserSessionResponse:
    user = _optional_user(request, svc)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_HOURS * 3600,
        httponly=True,
        samesite="lax",
    )


def _fetch_authorized_report(
    request: Request, svc: ScreeningPipelineService, analysis_id: str
) -> ScreeningAnalysisResult:
    clean_id = _validate_analysis_id(analysis_id)
    user = _optional_user(request, svc)
    try:
        result = svc.get_authorized_result(
            clean_id, requesting_user_id=(user.user_id if user is not None else None)
        )
    except AuthenticationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{clean_id}' not found.")
    return result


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
            "Privacy-first non-diagnostic behavioral indicator screening support, "
            "authenticated workspace history, and explainable PDF/HTML reporting service."
        ),
        version="0.6.0",
        lifespan=lifespan,
    )
    application.state.service = resolved_service

    @application.middleware("http")
    async def no_store_frontend_assets(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        if request.url.path in {"/", "/favicon.ico"} or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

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

    # ---------------- Authentication & User Workspace Endpoints ----------------

    @application.post("/api/v1/auth/register", response_model=UserSessionResponse)
    async def auth_register(
        request: Request, response: Response, payload: AuthRegisterRequest
    ) -> UserSessionResponse:
        svc = _get_service(request)
        try:
            user, raw_token = svc.store.register_user(
                full_name=payload.full_name,
                email=payload.email,
                password=payload.password,
            )
        except AuthenticationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        _set_session_cookie(response, raw_token)
        return user

    @application.post("/api/v1/auth/login", response_model=UserSessionResponse)
    async def auth_login(
        request: Request, response: Response, payload: AuthLoginRequest
    ) -> UserSessionResponse:
        svc = _get_service(request)
        try:
            user, raw_token = svc.store.login_user(
                email=payload.email,
                password=payload.password,
            )
        except AuthenticationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        _set_session_cookie(response, raw_token)
        return user

    @application.post("/api/v1/auth/demo", response_model=UserSessionResponse)
    async def auth_demo(request: Request, response: Response) -> UserSessionResponse:
        svc = _get_service(request)
        user, raw_token = svc.store.create_demo_session()
        _set_session_cookie(response, raw_token)
        return user

    @application.post("/api/v1/auth/logout")
    async def auth_logout(request: Request, response: Response) -> dict[str, str]:
        svc = _get_service(request)
        svc.store.revoke_session(request.cookies.get(SESSION_COOKIE_NAME))
        response.delete_cookie(key=SESSION_COOKIE_NAME)
        return {"status": "logged_out"}

    @application.get("/api/v1/auth/me", response_model=UserSessionResponse)
    async def auth_me(request: Request) -> UserSessionResponse:
        svc = _get_service(request)
        return _require_user(request, svc)

    @application.patch("/api/v1/auth/profile", response_model=UserSessionResponse)
    async def auth_update_profile(
        request: Request, payload: ProfileUpdateRequest
    ) -> UserSessionResponse:
        svc = _get_service(request)
        user = _require_user(request, svc)
        try:
            return svc.store.update_user_profile(
                user.user_id,
                full_name=payload.full_name,
                preferred_export=payload.preferred_export,
            )
        except AuthenticationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    # ---------------- Dashboard & Dataset Metadata Endpoints ----------------

    @application.get("/api/v1/dashboard", response_model=DashboardSummaryResponse)
    async def dashboard_summary(request: Request) -> DashboardSummaryResponse:
        svc = _get_service(request)
        user = _require_user(request, svc)
        return svc.get_dashboard_summary(user)

    @application.get("/api/v1/datasets", response_model=list[DatasetInfoSummary])
    async def list_datasets(request: Request) -> list[DatasetInfoSummary]:
        svc = _get_service(request)
        _ = _require_user(request, svc)
        return svc.get_dataset_inventory()

    # ---------------- Video QA, Analysis & Report Endpoints ----------------

    @application.post("/api/v1/analyze/video/quality-check", response_model=VideoQualityCheckResponse)
    async def check_video_quality(
        request: Request,
        file: UploadFile = File(...),
    ) -> VideoQualityCheckResponse:
        svc = _get_service(request)
        try:
            return await svc.check_video_quality_upload(file)
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @application.post("/api/v1/analyze/video", response_model=ScreeningAnalysisResult)
    async def analyze_video(
        request: Request,
        file: UploadFile = File(...),
        audio_cues_json: str | None = Form(default=None),
    ) -> ScreeningAnalysisResult:
        svc = _get_service(request)
        user = _optional_user(request, svc)
        cues = _parse_audio_cues_form(audio_cues_json)
        try:
            return await svc.analyze_video_upload(
                file,
                audio_cues=cues,
                user_id=(user.user_id if user is not None else None),
            )
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @application.post("/api/v1/analyze/skeleton", response_model=ScreeningAnalysisResult)
    async def analyze_skeleton(
        request: Request,
        payload: SkeletonAnalysisRequest,
    ) -> ScreeningAnalysisResult:
        svc = _get_service(request)
        user = _optional_user(request, svc)
        return svc.analyze_skeleton_payload(
            payload, user_id=(user.user_id if user is not None else None)
        )

    @application.get("/api/v1/reports", response_model=list[ReportHistoryItem])
    async def list_reports(request: Request) -> list[ReportHistoryItem]:
        svc = _get_service(request)
        user = _require_user(request, svc)
        _, items = svc.store.list_analyses_for_user(user.user_id, limit=50)
        return items

    @application.get("/api/v1/reports/{analysis_id}", response_model=ScreeningAnalysisResult)
    async def get_report_detail(request: Request, analysis_id: str) -> ScreeningAnalysisResult:
        svc = _get_service(request)
        return _fetch_authorized_report(request, svc, analysis_id)

    @application.delete("/api/v1/reports/{analysis_id}")
    async def delete_report(request: Request, analysis_id: str) -> dict[str, str]:
        svc = _get_service(request)
        user = _require_user(request, svc)
        clean_id = _validate_analysis_id(analysis_id)
        deleted = svc.store.delete_analysis_for_user(clean_id, user.user_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Report '{clean_id}' not found.")
        return {"status": "deleted", "analysis_id": clean_id}

    @application.delete("/api/v1/reports")
    async def clear_my_reports(request: Request) -> dict[str, int]:
        svc = _get_service(request)
        user = _require_user(request, svc)
        count = svc.store.clear_analyses_for_user(user.user_id)
        return {"deleted_count": count}

    @application.get("/api/v1/reports/{analysis_id}/pdf")
    async def download_report_pdf(request: Request, analysis_id: str) -> Response:
        svc = _get_service(request)
        result = _fetch_authorized_report(request, svc, analysis_id)
        pdf_bytes = generate_screening_report_pdf(
            result, chart_dpi=svc.app_config.reporting.chart_dpi
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="asdinsight_report_{result.analysis_id}.pdf"'
            },
        )

    @application.get("/api/v1/reports/{analysis_id}/html")
    async def download_report_html(request: Request, analysis_id: str) -> HTMLResponse:
        svc = _get_service(request)
        result = _fetch_authorized_report(request, svc, analysis_id)
        html_doc = generate_screening_report_html(result)
        return HTMLResponse(
            content=html_doc,
            headers={
                "Content-Disposition": f'attachment; filename="asdinsight_report_{result.analysis_id}.html"'
            },
        )

    @application.get("/api/v1/reports/{analysis_id}/json")
    async def download_report_json(request: Request, analysis_id: str) -> JSONResponse:
        svc = _get_service(request)
        result = _fetch_authorized_report(request, svc, analysis_id)
        content: dict[str, Any] = result.model_dump(mode="json")
        return JSONResponse(
            content=content,
            headers={
                "Content-Disposition": f'attachment; filename="asdinsight_report_{result.analysis_id}.json"'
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
