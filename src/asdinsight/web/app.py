"""FastAPI application factory and Phase 5 API routes for ASDInsight."""

from __future__ import annotations

import hmac
import json
import re
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from asdinsight import __version__
from asdinsight.config import AppConfig, TrainingConfig
from asdinsight.models.research_activity import ActivityInputValidationError
from asdinsight.models.temporal_evaluation import (
    TemporalEvaluationDashboardResponse,
    load_temporal_evaluation_dashboard,
)
from asdinsight.models.final_validation_api import (
    FinalValidationResponse,
    load_final_validation_report,
)
from asdinsight.models.research_inference import (
    OfflineResearchPredictionRequest,
    OfflineResearchPredictionResponse,
    OfflineSampleListResponse,
    ResearchModelError,
    ResearchModelsRegistryResponse,
    ResearchModelUnavailableError,
    OfflineResearchService,
)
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
    ResearchActivityEligibleAnalysisItem,
    ResearchActivityPredictionRequest,
    ResearchActivityPredictionResponse,
    ResearchActivityStatusResponse,
    ResearchEvaluationResponse,
    ScreeningAnalysisResult,
    SkeletonAnalysisRequest,
    UserSessionResponse,
    VideoQualityCheckResponse,
)
from asdinsight.web.portfolio_data import (
    build_synthetic_verification_request,
    get_portfolio_final_validation,
    get_portfolio_models_registry,
    get_portfolio_temporal_evaluation,
)
from asdinsight.web.service import ScreeningPipelineService, UploadValidationError
from asdinsight.web.store import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_HOURS,
    AuthenticationError,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
CSRF_COOKIE_NAME = "asdinsight_csrf"
CSRF_HEADER_NAME = "x-csrf-token"
_STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_CSRF_EXEMPT_PATHS = frozenset(
    {
        "/api/v1/auth/login",
        "/api/v1/auth/register",
        "/api/v1/auth/demo",
    }
)
_ANALYSIS_AUTH_PATHS = frozenset(
    {
        "/api/v1/analyze/video/quality-check",
        "/api/v1/analyze/video",
        "/api/v1/analyze/skeleton",
        "/api/v1/portfolio/analyze-synthetic",
        "/api/v1/reports/pdf",
        "/api/v1/research/activity/predict",
        "/api/v1/research/offline/predict",
    }
)
_PORTFOLIO_BLOCKED_PATHS = frozenset(
    {
        "/api/v1/auth/register",
        "/api/v1/auth/login",
        "/api/v1/analyze/video/quality-check",
        "/api/v1/analyze/video",
        "/api/v1/analyze/skeleton",
        "/api/v1/reports/pdf",
        "/api/v1/research/offline/samples",
        "/api/v1/research/offline/predict",
        "/api/v1/research/activity/predict",
        "/api/v1/research/activity/analyses",
    }
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class _AuthRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by (client_ip, bucket)."""

    def __init__(self, max_attempts: int, window_sec: int) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.window_sec = max(1, int(window_sec))
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = {}

    def check_and_record(self, client_ip: str, bucket: str) -> int | None:
        """Return Retry-After seconds if rate-limited, else record attempt and return None."""
        now = time.monotonic()
        cutoff = now - self.window_sec
        key = (client_ip or "unknown", bucket)
        with self._lock:
            dq = self._hits.get(key)
            if dq is None:
                dq = deque()
                self._hits[key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_attempts:
                retry_after = max(1, int(self.window_sec - (now - dq[0])) + 1)
                return retry_after
            dq.append(now)
            # Defensively drop stale buckets when map grows large.
            if len(self._hits) > 2048:
                stale_keys = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                for sk in stale_keys:
                    self._hits.pop(sk, None)
        return None
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0%" stop-color="#4F46E5"/><stop offset="100%" stop-color="#0D9488"/>'
    '</linearGradient></defs>'
    '<rect width="64" height="64" rx="15" fill="#0F172A"/>'
    '<path d="M13 21v-8h8M43 13h8v8M13 43v8h8M51 43v8h-8" stroke="url(#g)" stroke-width="2.4" stroke-linecap="round" fill="none" opacity="0.65"/>'
    '<path d="M32 18L21 29M32 18l11 11M21 29l22 0M21 29l-4 13M43 29l4-10M32 29v16M32 45l-8 8M32 45l8 8" '
    'stroke="url(#g)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
    '<circle cx="32" cy="18" r="4.8" fill="#F8FAFC"/>'
    '<circle cx="21" cy="29" r="3.4" fill="#4F46E5" stroke="#F8FAFC" stroke-width="1.5"/>'
    '<circle cx="43" cy="29" r="3.4" fill="#0D9488" stroke="#F8FAFC" stroke-width="1.5"/>'
    '<circle cx="47" cy="19" r="3" fill="#8B5CF6" stroke="#F8FAFC" stroke-width="1.3"/>'
    '<circle cx="32" cy="45" r="3.2" fill="#F8FAFC"/>'
    '</svg>'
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


def _resolve_analysis_user(
    request: Request, svc: ScreeningPipelineService
) -> UserSessionResponse | None:
    """Require authentication unless app.allow_public_demo_analysis is explicitly enabled."""
    user = _optional_user(request, svc)
    if user is not None:
        return user
    if svc.app_config.app.allow_public_demo_analysis:
        return None
    raise HTTPException(status_code=401, detail="Authentication required.")


def _client_ip(request: Request) -> str:
    return request.client.host if request.client is not None and request.client.host else "unknown"


def _enforce_rate_limit(request: Request, bucket: str) -> None:
    limiter: _AuthRateLimiter = request.app.state.auth_rate_limiter
    retry_after = limiter.check_and_record(_client_ip(request), bucket)
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many authentication attempts. Please wait and try again.",
            headers={"Retry-After": str(retry_after)},
        )


def _set_session_cookies(
    response: Response,
    token: str,
    *,
    secure: bool,
    max_age_sec: int = SESSION_TTL_HOURS * 3600,
) -> None:
    csrf_token = secrets.token_urlsafe(32)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=max_age_sec,
        httponly=True,
        samesite="lax",
        secure=secure,
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        max_age=max_age_sec,
        httponly=False,  # Intentionally readable by same-origin JS for double-submit header.
        samesite="lax",
        secure=secure,
    )


def _clear_session_cookies(response: Response, *, secure: bool) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=secure,
    )
    response.delete_cookie(
        key=CSRF_COOKIE_NAME,
        httponly=False,
        samesite="lax",
        secure=secure,
    )


def _fetch_authorized_report(
    request: Request, svc: ScreeningPipelineService, analysis_id: str
) -> ScreeningAnalysisResult:
    clean_id = _validate_analysis_id(analysis_id)
    user = _require_user(request, svc)
    try:
        result = svc.get_authorized_result(clean_id, requesting_user_id=user.user_id)
    except AuthenticationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{clean_id}' not found.")
    return result


class _StreamBodySizeLimitMiddleware:
    """Pure ASGI body-byte limiter enforcing max request size even for chunked/streamed requests."""

    def __init__(self, app: Any, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max(1024, int(max_bytes))

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") not in _STATE_CHANGING_METHODS:
            await self.app(scope, receive, send)
            return

        # Fast-reject declared oversized Content-Length before reading body.
        for k, v in scope.get("headers") or []:
            if k.lower() == b"content-length":
                try:
                    if int(v.decode("latin-1")) > self.max_bytes:
                        resp = JSONResponse(
                            status_code=413,
                            content={"detail": f"Request payload exceeds portfolio demo limit ({self.max_bytes // 1024} KB)."},
                        )
                        await resp(scope, receive, send)
                        return
                except ValueError:
                    resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
                    await resp(scope, receive, send)
                    return

        bytes_seen = 0
        chunks: list[dict[str, Any]] = []
        while True:
            message = await receive()
            if message["type"] != "http.request":
                chunks.append(message)
                break
            body = message.get("body", b"")
            bytes_seen += len(body)
            if bytes_seen > self.max_bytes:
                resp = JSONResponse(
                    status_code=413,
                    content={"detail": f"Request payload exceeds portfolio demo limit ({self.max_bytes // 1024} KB)."},
                )
                await resp(scope, receive, send)
                return
            chunks.append(message)
            if not message.get("more_body", False):
                break

        idx = 0

        async def replay_receive() -> dict[str, Any]:
            nonlocal idx
            if idx < len(chunks):
                msg = chunks[idx]
                idx += 1
                return msg
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)


def create_app(
    service: ScreeningPipelineService | None = None,
    *,
    app_config: AppConfig | None = None,
    training_config: TrainingConfig | None = None,
) -> FastAPI:
    """Create and configure the ASDInsight FastAPI web and screening-support API."""
    owns_service = service is None
    resolved_service = service or ScreeningPipelineService(
        app_config=app_config,
        training_config=training_config,
    )
    app_meta = resolved_service.app_config.app

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        fastapi_app.state.service.run_maintenance_cleanup(force=True)
        try:
            yield
        finally:
            if owns_service:
                fastapi_app.state.service.close()

    application = FastAPI(
        title="ASDInsight — Behavioral Screening-Support API",
        description=(
            "Privacy-first non-diagnostic behavioral indicator screening support, "
            "authenticated workspace history, and explainable PDF/HTML reporting service."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    application.state.service = resolved_service
    application.state.auth_rate_limiter = _AuthRateLimiter(
        max_attempts=app_meta.auth_rate_limit_max_attempts,
        window_sec=app_meta.auth_rate_limit_window_sec,
    )
    if app_meta.portfolio_mode:
        application.add_middleware(
            _StreamBodySizeLimitMiddleware,
            max_bytes=app_meta.max_request_body_kb * 1024,
        )
    application.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(app_meta.allowed_hosts),
    )

    @application.middleware("http")
    async def security_and_csrf_middleware(request: Request, call_next: Any) -> Response:
        svc: ScreeningPipelineService = request.app.state.service
        svc.run_maintenance_cleanup(force=False)
        is_portfolio = svc.app_config.app.portfolio_mode

        # Reject oversized payloads fast in public portfolio mode before buffering into RAM.
        if is_portfolio and request.method in _STATE_CHANGING_METHODS:
            raw_len = request.headers.get("content-length")
            if raw_len is not None:
                try:
                    content_len = int(raw_len)
                except ValueError:
                    return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
                max_bytes = svc.app_config.app.max_request_body_kb * 1024
                if content_len > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": f"Request payload exceeds portfolio demo limit ({svc.app_config.app.max_request_body_kb} KB)."},
                    )

        # Enforce strict public portfolio mode boundaries server-side (zero personal data /
        # zero personal video uploads / zero unverified model binaries).
        if is_portfolio and request.url.path in _PORTFOLIO_BLOCKED_PATHS:
            return JSONResponse(
                status_code=403,
                content={
                    "detail": (
                        "Disabled in public portfolio mode. Use an isolated guest session ('Get Started') "
                        "and the built-in non-person synthetic verification sequence; personal uploads, "
                        "personal accounts, and unverified research model binaries are blocked online."
                    )
                },
            )

        if (
            svc.app_config.app.csrf_enabled
            and request.method in _STATE_CHANGING_METHODS
            and request.url.path not in _CSRF_EXEMPT_PATHS
            and SESSION_COOKIE_NAME in request.cookies
        ):
            csrf_cookie = request.cookies.get(CSRF_COOKIE_NAME, "")
            csrf_header = request.headers.get(CSRF_HEADER_NAME, "")
            if not csrf_cookie or not csrf_header or not hmac.compare_digest(csrf_cookie, csrf_header):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "CSRF validation failed: missing or invalid X-CSRF-Token header."},
                )

        # Enforce analysis/report auth BEFORE FastAPI body/multipart parsing so malformed
        # unauthenticated requests return 401 instead of 422.
        if (
            request.method == "POST"
            and request.url.path in _ANALYSIS_AUTH_PATHS
            and (is_portfolio or not svc.app_config.app.allow_public_demo_analysis)
            and _optional_user(request, svc) is None
        ):
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required."},
            )

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
            "frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
        )
        if svc.app_config.app.session_cookie_secure:
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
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

    @application.get("/api/v1/portfolio/config")
    async def portfolio_config(request: Request) -> dict[str, Any]:
        """Return public non-sensitive runtime capability flags so the UI adapts cleanly."""
        svc = _get_service(request)
        pm = svc.app_config.app.portfolio_mode
        return {
            "portfolio_mode": pm,
            "registration_enabled": not pm,
            "login_enabled": not pm,
            "live_video_upload_enabled": not pm,
            "raw_skeleton_upload_enabled": not pm,
            "offline_model_inference_enabled": not pm,
            "synthetic_demo_enabled": True,
            "precomputed_research_summaries": pm,
            "demo_user_ttl_hours": svc.app_config.app.demo_user_ttl_hours,
        }

    @application.post("/api/v1/portfolio/analyze-synthetic", response_model=ScreeningAnalysisResult)
    async def portfolio_analyze_synthetic(request: Request) -> ScreeningAnalysisResult:
        """Run the real in-memory behavioral pipeline on the built-in non-person synthetic sequence."""
        svc = _get_service(request)
        user = _require_user(request, svc)
        payload = build_synthetic_verification_request()
        res = svc.analyze_skeleton_payload(payload, user_id=user.user_id)
        if svc.app_config.app.portfolio_mode and user.is_demo:
            svc.store.enforce_user_report_cap(
                user.user_id,
                max_reports=svc.app_config.app.max_reports_per_demo_user,
            )
        return res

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
        _enforce_rate_limit(request, "register")
        svc = _get_service(request)
        try:
            user, raw_token = svc.store.register_user(
                full_name=payload.full_name,
                email=payload.email,
                password=payload.password,
            )
        except AuthenticationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        _set_session_cookies(response, raw_token, secure=svc.app_config.app.session_cookie_secure)
        return user

    @application.post("/api/v1/auth/login", response_model=UserSessionResponse)
    async def auth_login(
        request: Request, response: Response, payload: AuthLoginRequest
    ) -> UserSessionResponse:
        _enforce_rate_limit(request, "login")
        svc = _get_service(request)
        try:
            user, raw_token = svc.store.login_user(
                email=payload.email,
                password=payload.password,
            )
        except AuthenticationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        _set_session_cookies(response, raw_token, secure=svc.app_config.app.session_cookie_secure)
        return user

    @application.post("/api/v1/auth/demo", response_model=UserSessionResponse)
    async def auth_demo(request: Request, response: Response) -> UserSessionResponse:
        _enforce_rate_limit(request, "demo")
        svc = _get_service(request)
        app_cfg = svc.app_config.app
        if app_cfg.portfolio_mode:
            svc.run_maintenance_cleanup(force=True)
            guest_ttl = min(app_cfg.portfolio_guest_session_ttl_hours, 2)
            max_guests = app_cfg.max_active_demo_users
        else:
            guest_ttl = SESSION_TTL_HOURS
            max_guests = None
        try:
            user, raw_token = svc.store.create_demo_session(
                session_ttl_hours=guest_ttl,
                max_active_demo_users=max_guests,
            )
        except AuthenticationError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail=str(exc),
                headers={"Retry-After": "60"} if exc.status_code == 503 else None,
            ) from exc
        _set_session_cookies(
            response,
            raw_token,
            secure=app_cfg.session_cookie_secure,
            max_age_sec=guest_ttl * 3600,
        )
        return user

    @application.post("/api/v1/auth/logout")
    async def auth_logout(request: Request, response: Response) -> dict[str, str]:
        svc = _get_service(request)
        svc.store.revoke_session(request.cookies.get(SESSION_COOKIE_NAME))
        _clear_session_cookies(response, secure=svc.app_config.app.session_cookie_secure)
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

    # ---------------- Isolated Research Activity Recognition (Non-Diagnostic) ----------------

    @application.get(
        "/api/v1/research/activity/status",
        response_model=ResearchActivityStatusResponse,
    )
    async def research_activity_status(request: Request) -> ResearchActivityStatusResponse:
        svc = _get_service(request)
        _ = _require_user(request, svc)
        return svc.get_research_activity_status()

    @application.get(
        "/api/v1/research/activity/evaluation",
        response_model=ResearchEvaluationResponse,
    )
    async def research_activity_evaluation(request: Request) -> ResearchEvaluationResponse:
        svc = _get_service(request)
        _ = _require_user(request, svc)
        return svc.get_research_evaluation_report()

    @application.get(
        "/api/v1/research/temporal-evaluation",
        response_model=TemporalEvaluationDashboardResponse,
    )
    async def research_temporal_evaluation(request: Request) -> TemporalEvaluationDashboardResponse:
        svc = _get_service(request)
        _ = _require_user(request, svc)
        asd_status = "unavailable" if svc.model_bundle is None else "loaded"
        if svc.app_config.app.portfolio_mode:
            return get_portfolio_temporal_evaluation(asd_diagnostic_model_status=asd_status)
        return load_temporal_evaluation_dashboard(asd_diagnostic_model_status=asd_status)

    @application.get(
        "/api/v1/research/final-validation",
        response_model=FinalValidationResponse,
    )
    async def research_final_validation(request: Request) -> FinalValidationResponse:
        svc = _get_service(request)
        _ = _require_user(request, svc)
        asd_status = "unavailable" if svc.model_bundle is None else "loaded"
        if svc.app_config.app.portfolio_mode:
            return get_portfolio_final_validation(asd_diagnostic_model_status=asd_status)
        res = load_final_validation_report()
        return res.model_copy(update={"asd_diagnostic_model_status": asd_status})

    # ---------------- Workflow A: Offline ROMP2D Research Inference (Non-Diagnostic) ----------------

    offline_service = OfflineResearchService()
    application.state.offline_research_service = offline_service

    @application.get(
        "/api/v1/research/models",
        response_model=ResearchModelsRegistryResponse,
    )
    async def research_models_registry(request: Request) -> ResearchModelsRegistryResponse:
        svc = _get_service(request)
        _ = _require_user(request, svc)
        asd_status = "unavailable" if svc.model_bundle is None else "loaded"
        if svc.app_config.app.portfolio_mode:
            return get_portfolio_models_registry(asd_diagnostic_model_status=asd_status)
        off_svc: OfflineResearchService = request.app.state.offline_research_service
        return off_svc.list_models(asd_diagnostic_model_status=asd_status)

    @application.get(
        "/api/v1/research/offline/samples",
        response_model=OfflineSampleListResponse,
    )
    async def research_offline_samples(
        request: Request,
        per_class: int = 2,
    ) -> OfflineSampleListResponse:
        svc = _get_service(request)
        _ = _require_user(request, svc)
        off_svc: OfflineResearchService = request.app.state.offline_research_service
        return off_svc.list_offline_samples(per_class=per_class)

    @application.post(
        "/api/v1/research/offline/predict",
        response_model=OfflineResearchPredictionResponse,
    )
    async def research_offline_predict(
        request: Request,
        payload: OfflineResearchPredictionRequest,
    ) -> OfflineResearchPredictionResponse:
        svc = _get_service(request)
        user = _require_user(request, svc)
        analysis_input_type: str | None = None
        if payload.analysis_id is not None:
            saved = _fetch_authorized_report(request, svc, payload.analysis_id)
            analysis_input_type = saved.input_type
            _ = user
        off_svc: OfflineResearchService = request.app.state.offline_research_service
        try:
            return off_svc.predict(payload, analysis_input_type=analysis_input_type)
        except ResearchModelError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
        except ResearchModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get(
        "/api/v1/research/activity/analyses",
        response_model=list[ResearchActivityEligibleAnalysisItem],
    )
    async def research_activity_analyses(
        request: Request,
    ) -> list[ResearchActivityEligibleAnalysisItem]:
        svc = _get_service(request)
        user = _require_user(request, svc)
        try:
            return svc.list_research_activity_analyses_for_user(user.user_id, limit=50)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post(
        "/api/v1/research/activity/predict",
        response_model=ResearchActivityPredictionResponse,
    )
    async def research_activity_predict(
        request: Request,
        payload: ResearchActivityPredictionRequest,
    ) -> ResearchActivityPredictionResponse:
        svc = _get_service(request)
        user = _require_user(request, svc)
        try:
            return svc.predict_research_activity_request(
                payload,
                requesting_user_id=user.user_id,
            )
        except ActivityInputValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except AuthenticationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    # ---------------- Video QA, Analysis & Report Endpoints ----------------

    @application.post("/api/v1/analyze/video/quality-check", response_model=VideoQualityCheckResponse)
    async def check_video_quality(
        request: Request,
        file: UploadFile = File(...),
    ) -> VideoQualityCheckResponse:
        svc = _get_service(request)
        _ = _resolve_analysis_user(request, svc)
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
        user = _resolve_analysis_user(request, svc)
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
        user = _resolve_analysis_user(request, svc)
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
                "Content-Disposition": f'attachment; filename="asdinsight_report_{result.analysis_id}.pdf"',
                "X-Report-Provenance": "server_verified",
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
                "Content-Disposition": f'attachment; filename="asdinsight_report_{result.analysis_id}.html"',
                "X-Report-Provenance": "server_verified",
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
                "Content-Disposition": f'attachment; filename="asdinsight_report_{result.analysis_id}.json"',
                "X-Report-Provenance": "server_verified",
            },
        )

    @application.post("/api/v1/reports/pdf")
    async def render_report_pdf(
        request: Request,
        result: ScreeningAnalysisResult,
    ) -> Response:
        svc = _get_service(request)
        _ = _resolve_analysis_user(request, svc)
        clean_id = _validate_analysis_id(result.analysis_id)
        # Never allow a client-supplied payload to impersonate a server-verified report.
        unverified_result = result.model_copy(
            update={
                "report_provenance": "client_supplied_unverified",
                "privacy": result.privacy.model_copy(
                    update={
                        "ephemeral_processing_only": False,
                        "raw_media_deleted": False,
                        "persistent_media_stored": False,
                        "note": (
                            "Client-supplied payload rendered on demand; server did not verify "
                            "original analysis execution, scores, or media deletion."
                        ),
                    }
                ),
            }
        )
        pdf_bytes = generate_screening_report_pdf(
            unverified_result, chart_dpi=svc.app_config.reporting.chart_dpi
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="asdinsight_unverified_client_report_{clean_id}.pdf"'
                ),
                "X-Report-Provenance": "client_supplied_unverified",
            },
        )

    return application


class _LazyASGIApp:
    """Defers create_app() (and SQLite initialization) until the server actually handles ASGI traffic."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._app: FastAPI | None = None

    def get_app(self) -> FastAPI:
        if self._app is None:
            with self._lock:
                if self._app is None:
                    self._app = create_app()
        return self._app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        await self.get_app()(scope, receive, send)


app = _LazyASGIApp()
