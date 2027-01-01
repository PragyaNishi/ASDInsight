"""SQLite-backed authentication, scrypt password hashing, session management, and report history."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from asdinsight.schemas import (
    ReportHistoryItem,
    ScreeningAnalysisResult,
    UserSessionResponse,
)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
SESSION_COOKIE_NAME = "asdinsight_session"
SESSION_TTL_HOURS = 24


class AuthenticationError(ValueError):
    """Raised on authentication, validation, or duplicate-registration errors."""

    def __init__(self, message: str, *, status_code: int = 401) -> None:
        super().__init__(message)
        self.status_code = status_code


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, salt_hex, digest_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False

    candidate = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=len(expected),
    )
    return hmac.compare_digest(candidate, expected)


def _hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class LocalStateStore:
    """Thread-safe SQLite store for user accounts, hashed sessions, and derived report history."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    preferred_export TEXT NOT NULL DEFAULT 'pdf',
                    created_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    created_at_utc TEXT NOT NULL,
                    input_type TEXT NOT NULL,
                    source_filename TEXT,
                    qa_status TEXT NOT NULL,
                    indicator_tier TEXT NOT NULL,
                    model_loaded INTEGER NOT NULL,
                    raw_media_deleted INTEGER NOT NULL,
                    result_json TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_analyses_user_created
                    ON analyses(user_id, created_at_utc DESC);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def cleanup_expired_sessions_and_demo_users(
        self,
        *,
        demo_ttl_hours: int = 24,
    ) -> dict[str, int]:
        """Delete expired sessions and stale demo accounts with no active sessions.

        Registered accounts (is_demo = 0) are never removed by cleanup.
        """
        now = _utc_now()
        now_iso = now.isoformat()
        demo_cutoff_iso = (now - timedelta(hours=demo_ttl_hours)).isoformat()
        with self._lock:
            before_analyses = int(
                self._conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            )
            cur_sess = self._conn.execute(
                "DELETE FROM sessions WHERE expires_at_utc < ?",
                (now_iso,),
            )
            expired_sessions = int(cur_sess.rowcount or 0)
            cur_demo = self._conn.execute(
                """
                DELETE FROM users
                WHERE is_demo = 1
                  AND (
                      created_at_utc < ?
                      OR NOT EXISTS (
                          SELECT 1 FROM sessions s WHERE s.user_id = users.user_id
                      )
                  )
                """,
                (demo_cutoff_iso,),
            )
            stale_demos = int(cur_demo.rowcount or 0)
            after_analyses = int(
                self._conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            )
            self._conn.commit()
        return {
            "expired_sessions_deleted": expired_sessions,
            "stale_demo_users_deleted": stale_demos,
            "demo_analyses_deleted": max(0, before_analyses - after_analyses),
        }

    def register_user(
        self,
        *,
        full_name: str,
        email: str,
        password: str,
    ) -> tuple[UserSessionResponse, str]:
        cleaned_name = full_name.strip()
        cleaned_email = email.strip().lower()
        if len(cleaned_name) < 2:
            raise AuthenticationError("Full name must contain at least 2 characters.", status_code=422)
        if not _EMAIL_RE.match(cleaned_email):
            raise AuthenticationError("Please provide a valid email address.", status_code=422)
        if len(password) < 8:
            raise AuthenticationError("Password must be at least 8 characters long.", status_code=422)

        user_id = f"usr_{uuid.uuid4().hex[:12]}"
        now_iso = _utc_now().isoformat()
        pw_hash = _hash_password(password)

        with self._lock:
            existing = self._conn.execute(
                "SELECT 1 FROM users WHERE email = ?", (cleaned_email,)
            ).fetchone()
            if existing is not None:
                raise AuthenticationError(
                    "An account with this email already exists. Please sign in instead.",
                    status_code=409,
                )
            self._conn.execute(
                """
                INSERT INTO users (user_id, full_name, email, password_hash, is_demo, preferred_export, created_at_utc)
                VALUES (?, ?, ?, ?, 0, 'pdf', ?)
                """,
                (user_id, cleaned_name, cleaned_email, pw_hash, now_iso),
            )
            self._conn.commit()

        raw_token = self._create_session_unlocked_safe(user_id)
        user = UserSessionResponse(
            user_id=user_id,
            full_name=cleaned_name,
            email=cleaned_email,
            is_demo=False,
            auth_mode="local_scrypt_session",
            preferred_export="pdf",
            created_at_utc=now_iso,
        )
        return user, raw_token

    def login_user(self, *, email: str, password: str) -> tuple[UserSessionResponse, str]:
        cleaned_email = email.strip().lower()
        if not cleaned_email or not password:
            raise AuthenticationError("Email and password are required.", status_code=422)

        with self._lock:
            row = self._conn.execute(
                """
                SELECT user_id, full_name, email, password_hash, is_demo, preferred_export, created_at_utc
                FROM users
                WHERE email = ? AND is_demo = 0
                """,
                (cleaned_email,),
            ).fetchone()

        if row is None or not _verify_password(password, str(row["password_hash"])):
            raise AuthenticationError("Incorrect email address or password.", status_code=401)

        raw_token = self._create_session_unlocked_safe(str(row["user_id"]))
        user = UserSessionResponse(
            user_id=str(row["user_id"]),
            full_name=str(row["full_name"]),
            email=str(row["email"]),
            is_demo=False,
            auth_mode="local_scrypt_session",
            preferred_export=str(row["preferred_export"]),  # type: ignore[arg-type]
            created_at_utc=str(row["created_at_utc"]),
        )
        return user, raw_token

    def create_demo_session(
        self,
        *,
        session_ttl_hours: int = SESSION_TTL_HOURS,
        max_active_demo_users: int | None = None,
    ) -> tuple[UserSessionResponse, str]:
        if max_active_demo_users is not None:
            now_iso = _utc_now().isoformat()
            with self._lock:
                row = self._conn.execute(
                    """
                    SELECT COUNT(DISTINCT u.user_id) AS cnt
                    FROM users u
                    JOIN sessions s ON s.user_id = u.user_id
                    WHERE u.is_demo = 1 AND s.expires_at_utc >= ?
                    """,
                    (now_iso,),
                ).fetchone()
                active_demos = int(row["cnt"]) if row is not None else 0
            if active_demos >= max_active_demo_users:
                raise AuthenticationError(
                    "Temporary guest session capacity reached. Please try again shortly.",
                    status_code=503,
                )

        demo_id = f"demo_{uuid.uuid4().hex[:10]}"
        demo_email = f"{demo_id}@local-demo.invalid"
        now_iso = _utc_now().isoformat()
        # Demo users are explicitly tagged and carry an unguessable random lock hash.
        locked_hash = _hash_password(secrets.token_urlsafe(32))

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO users (user_id, full_name, email, password_hash, is_demo, preferred_export, created_at_utc)
                VALUES (?, 'Local Demo Researcher', ?, ?, 1, 'pdf', ?)
                """,
                (demo_id, demo_email, locked_hash, now_iso),
            )
            self._conn.commit()

        raw_token = self._create_session_unlocked_safe(demo_id, ttl_hours=session_ttl_hours)
        user = UserSessionResponse(
            user_id=demo_id,
            full_name="Local Demo Researcher",
            email="Local Demonstration Session",
            is_demo=True,
            auth_mode="demo_session",
            preferred_export="pdf",
            created_at_utc=now_iso,
        )
        return user, raw_token

    def _create_session_unlocked_safe(
        self, user_id: str, *, ttl_hours: int = SESSION_TTL_HOURS
    ) -> str:
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_session_token(raw_token)
        now = _utc_now()
        exp = now + timedelta(hours=max(1, int(ttl_hours)))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (token_hash, user_id, created_at_utc, expires_at_utc)
                VALUES (?, ?, ?, ?)
                """,
                (token_hash, user_id, now.isoformat(), exp.isoformat()),
            )
            self._conn.commit()
        return raw_token

    def enforce_user_report_cap(self, user_id: str, *, max_reports: int) -> int:
        """Retain at most `max_reports` newest analyses for `user_id` to bound SQLite growth."""
        cap = max(1, int(max_reports))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT analysis_id FROM analyses
                WHERE user_id = ?
                ORDER BY created_at_utc DESC
                LIMIT -1 OFFSET ?
                """,
                (user_id, cap),
            ).fetchall()
            if not rows:
                return 0
            stale_ids = [str(r["analysis_id"]) for r in rows]
            placeholders = ",".join("?" for _ in stale_ids)
            cur = self._conn.execute(
                f"DELETE FROM analyses WHERE user_id = ? AND analysis_id IN ({placeholders})",
                (user_id, *stale_ids),
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    def get_user_for_token(self, raw_token: str | None) -> UserSessionResponse | None:
        if not raw_token:
            return None
        token_hash = _hash_session_token(raw_token)
        now_iso = _utc_now().isoformat()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT u.user_id, u.full_name, u.email, u.is_demo, u.preferred_export, u.created_at_utc, s.expires_at_utc
                FROM sessions s
                JOIN users u ON u.user_id = s.user_id
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if str(row["expires_at_utc"]) < now_iso:
                self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                self._conn.commit()
                return None

        is_demo = bool(row["is_demo"])
        return UserSessionResponse(
            user_id=str(row["user_id"]),
            full_name=str(row["full_name"]),
            email="Local Demonstration Session" if is_demo else str(row["email"]),
            is_demo=is_demo,
            auth_mode="demo_session" if is_demo else "local_scrypt_session",
            preferred_export=str(row["preferred_export"]),  # type: ignore[arg-type]
            created_at_utc=str(row["created_at_utc"]),
        )

    def revoke_session(self, raw_token: str | None) -> None:
        if not raw_token:
            return
        token_hash = _hash_session_token(raw_token)
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
            self._conn.commit()

    def update_user_profile(
        self,
        user_id: str,
        *,
        full_name: str,
        preferred_export: str,
    ) -> UserSessionResponse:
        cleaned_name = full_name.strip()
        if len(cleaned_name) < 2:
            raise AuthenticationError("Full name must contain at least 2 characters.", status_code=422)
        with self._lock:
            self._conn.execute(
                """
                UPDATE users
                SET full_name = ?, preferred_export = ?
                WHERE user_id = ?
                """,
                (cleaned_name, preferred_export, user_id),
            )
            self._conn.commit()
            row = self._conn.execute(
                """
                SELECT user_id, full_name, email, is_demo, preferred_export, created_at_utc
                FROM users
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
        if row is None:
            raise AuthenticationError("Authenticated account not found.", status_code=404)
        is_demo = bool(row["is_demo"])
        return UserSessionResponse(
            user_id=str(row["user_id"]),
            full_name=str(row["full_name"]),
            email="Local Demonstration Session" if is_demo else str(row["email"]),
            is_demo=is_demo,
            auth_mode="demo_session" if is_demo else "local_scrypt_session",
            preferred_export=str(row["preferred_export"]),  # type: ignore[arg-type]
            created_at_utc=str(row["created_at_utc"]),
        )

    def save_analysis(
        self,
        result: ScreeningAnalysisResult,
        *,
        user_id: str | None,
    ) -> None:
        if not user_id:
            return
        qa_status = result.qa_report.status if result.qa_report is not None else "skeleton_json"
        tier = (
            result.prediction.indicator_tier
            if result.prediction is not None
            else ("model_not_loaded" if not result.model_loaded else "not_computed")
        )
        payload_json = result.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO analyses (
                    analysis_id, user_id, created_at_utc, input_type, source_filename,
                    qa_status, indicator_tier, model_loaded, raw_media_deleted, result_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.analysis_id,
                    user_id,
                    result.created_at_utc,
                    result.input_type,
                    result.source_filename,
                    qa_status,
                    tier,
                    1 if result.model_loaded else 0,
                    1 if result.privacy.raw_media_deleted else 0,
                    payload_json,
                ),
            )
            self._conn.commit()

    def list_analyses_for_user(
        self, user_id: str, *, limit: int = 50
    ) -> tuple[int, list[ReportHistoryItem]]:
        with self._lock:
            total_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM analyses WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            rows = self._conn.execute(
                """
                SELECT analysis_id, created_at_utc, input_type, source_filename,
                       qa_status, indicator_tier, model_loaded, raw_media_deleted
                FROM analyses
                WHERE user_id = ?
                ORDER BY created_at_utc DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()

        total = int(total_row["cnt"]) if total_row is not None else 0
        items = [
            ReportHistoryItem(
                analysis_id=str(r["analysis_id"]),
                created_at_utc=str(r["created_at_utc"]),
                input_type=str(r["input_type"]),  # type: ignore[arg-type]
                source_filename=str(r["source_filename"]) if r["source_filename"] else None,
                qa_status=str(r["qa_status"]),
                indicator_tier=str(r["indicator_tier"]),
                model_loaded=bool(r["model_loaded"]),
                raw_media_deleted=bool(r["raw_media_deleted"]),
            )
            for r in rows
        ]
        return total, items

    def get_analysis_with_owner(
        self, analysis_id: str
    ) -> tuple[str | None, ScreeningAnalysisResult] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id, result_json FROM analyses WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
        if row is None:
            return None
        owner = str(row["user_id"]) if row["user_id"] is not None else None
        result = ScreeningAnalysisResult.model_validate_json(str(row["result_json"]))
        return owner, result

    def delete_analysis_for_user(self, analysis_id: str, user_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM analyses WHERE analysis_id = ? AND user_id = ?",
                (analysis_id, user_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def clear_analyses_for_user(self, user_id: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM analyses WHERE user_id = ?",
                (user_id,),
            )
            self._conn.commit()
            return int(cur.rowcount)
