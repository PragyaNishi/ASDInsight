# ASDInsight — Production Portfolio Demo Container (Lean, Non-Root, No Restricted Artifacts)
# Personal video uploads and unverified model binaries are excluded by design.

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=8000 \
    ASDINSIGHT_APP__ENVIRONMENT=prod \
    ASDINSIGHT_APP__PORTFOLIO_MODE=true \
    ASDINSIGHT_APP__SESSION_COOKIE_SECURE=true \
    ASDINSIGHT_APP__CSRF_ENABLED=true \
    ASDINSIGHT_APP__ALLOW_PUBLIC_DEMO_ANALYSIS=false \
    ASDINSIGHT_APP__TEMP_DIR=/tmp/asdinsight_portfolio/tmp \
    ASDINSIGHT_APP__REPORTS_DIR=/tmp/asdinsight_portfolio/reports \
    ASDINSIGHT_APP__DATABASE_PATH=/tmp/asdinsight_portfolio/portfolio_state.sqlite3 \
    ASDINSIGHT_APP__DEMO_USER_TTL_HOURS=2 \
    ASDINSIGHT_APP__SESSION_CLEANUP_INTERVAL_SEC=120 \
    ASDINSIGHT_APP__MAX_REQUEST_BODY_KB=512

WORKDIR /app

# Install lean runtime dependencies only (no mediapipe/jax/opencv/shap bloat)
COPY requirements-portfolio.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements-portfolio.txt

# Copy ONLY application source and runtime config (zero data/, artifacts/, .env, tests/)
COPY pyproject.toml ./
COPY configs ./configs
COPY src ./src

# Editable --no-deps install keeps PROJECT_ROOT=/app so configs/ and src/asdinsight/web/static/ resolve.
RUN python -m pip install --no-cache-dir --no-deps -e . \
    && groupadd --system --gid 10001 asdinsight \
    && useradd --system --uid 10001 --gid asdinsight --no-create-home --shell /usr/sbin/nologin asdinsight \
    && mkdir -p /tmp/asdinsight_portfolio/tmp /tmp/asdinsight_portfolio/reports /tmp/matplotlib \
    && chown -R asdinsight:asdinsight /tmp/asdinsight_portfolio /tmp/matplotlib /app

USER asdinsight

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/v1/health', timeout=4)"

# Single worker for bounded RAM under Render Free (512 MB).
# Binds to 0.0.0.0 and platform-provided $PORT; honors configurable proxy headers.
CMD ["sh", "-c", "exec python -m uvicorn asdinsight.web.app:app --host 0.0.0.0 --port \"${PORT:-8000}\" --workers 1 --proxy-headers --forwarded-allow-ips \"${FORWARDED_ALLOW_IPS:-*}\" --no-access-log"]
