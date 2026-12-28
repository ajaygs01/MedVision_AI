"""
Cryptographic security helpers for MediVision-AI Authentication:
- bcrypt password hashing & constant-time verification
- Short-lived JWT access tokens (HS256) with jti for immediate revocation
- SHA-256 hashing for refresh tokens and password reset tokens (never store raw tokens)
- Lightweight async-safe sliding-window rate limiter
"""

import hashlib
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Any, Deque, Dict, Optional, Tuple

import bcrypt
import jwt
from fastapi import HTTPException, status

from app.core.config import get_settings

# Ephemeral dev-only fallback secret generated once per process if JWT_SECRET_KEY is not set in env
_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(48)


def get_jwt_secret() -> str:
    settings = get_settings()
    if settings.jwt_secret_key and settings.jwt_secret_key.strip():
        return settings.jwt_secret_key.strip()
    if settings.environment == "production":
        raise RuntimeError("JWT_SECRET_KEY environment variable must be set in production!")
    return _EPHEMERAL_DEV_SECRET


def hash_password(password: str) -> str:
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_secure_token(nbytes: int = 48) -> str:
    return secrets.token_urlsafe(nbytes)


def create_access_token(user_id: str, email: str, role: str) -> Tuple[str, str, datetime]:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=settings.jwt_access_token_expire_minutes)
    jti = uuid.uuid4().hex
    payload: Dict[str, Any] = {
        "sub": user_id,
        "email": email,
        "role": role,
        "jti": jti,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, get_jwt_secret(), algorithm=settings.jwt_algorithm)
    return token, jti, expires_at


def decode_access_token(token: str) -> Dict[str, Any]:
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            get_jwt_secret(),
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp", "jti", "role"]},
        )
        if payload.get("type") != "access":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token type.",
            )
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has expired. Please refresh your session.",
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials.",
        )


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by endpoint + client IP."""

    def __init__(self):
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str, max_requests: int, window_seconds: int) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= max_requests:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Too many requests. Please wait {window_seconds} seconds and try again.",
                )
            dq.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter()
