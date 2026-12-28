"""
Authentication endpoints:
- POST /api/auth/register (USER or RESEARCHER only; blocks ADMIN)
- POST /api/auth/login (issues short-lived JWT + HTTP-only rotated refresh cookie)
- POST /api/auth/refresh (strict refresh token rotation)
- POST /api/auth/logout (revokes access JTI + refresh token + clears cookie)
- POST /api/auth/forgot-password (generates hashed single-use reset token + SMTP email)
- POST /api/auth/reset-password (validates token, updates password, revokes all sessions)
- GET  /api/auth/me (returns authenticated user profile)
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response, status

from app.core.auth_deps import get_client_ip, get_current_user
from app.core.config import get_settings
from app.core.security import (
    create_access_token,
    generate_secure_token,
    hash_password,
    hash_token,
    rate_limiter,
    verify_password,
)
from app.db.auth_db import (
    create_user,
    find_password_reset_token,
    find_refresh_token,
    find_user_by_email,
    find_user_by_id,
    mark_reset_token_used,
    revoke_access_jti,
    revoke_all_user_refresh_tokens,
    revoke_refresh_token,
    serialize_user,
    store_password_reset_token,
    store_refresh_token,
    update_user_fields,
)
from app.schemas.auth import (
    AuthTokenResponse,
    ForgotPasswordRequest,
    LoginRequest,
    RegisterRequest,
    ResetPasswordRequest,
    UserPublic,
)
from app.services.email_service import is_smtp_configured, send_password_reset_email

logger = logging.getLogger("medivision.api.auth")
router = APIRouter(prefix="/auth", tags=["Authentication"])

REFRESH_COOKIE_NAME = "medivision_refresh"


def _set_refresh_cookie(response: Response, raw_refresh: str, max_age_seconds: int) -> None:
    settings = get_settings()
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=raw_refresh,
        httponly=True,
        secure=settings.auth_cookie_secure or settings.environment == "production",
        samesite="lax",
        max_age=max_age_seconds,
        path="/api/auth",
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(key=REFRESH_COOKIE_NAME, path="/api/auth")


@router.post(
    "/register",
    response_model=UserPublic,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new USER or RESEARCHER account",
)
async def register(payload: RegisterRequest, request: Request):
    rate_limiter.check(f"register:{get_client_ip(request)}", max_requests=10, window_seconds=60)

    # Defense-in-depth: never allow public registration as ADMIN
    if str(payload.role).upper() not in {"USER", "RESEARCHER"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Public registration is restricted to USER and RESEARCHER roles.",
        )

    existing = await find_user_by_email(payload.email)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )

    password_hash = hash_password(payload.password)
    doc = await create_user(
        full_name=payload.full_name,
        email=payload.email,
        password_hash=password_hash,
        role=payload.role,
        phone=payload.phone,
        terms_accepted=payload.accept_terms,
    )
    logger.info(f"Registered new user: {doc['email']} (role={doc['role']})")
    return UserPublic(**serialize_user(doc))


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    summary="Authenticate user and issue JWT + refresh cookie",
)
async def login(payload: LoginRequest, request: Request, response: Response):
    rate_limiter.check(f"login:{get_client_ip(request)}", max_requests=15, window_seconds=60)

    user_doc = await find_user_by_email(payload.email)
    if not user_doc or not verify_password(payload.password, user_doc.get("password_hash", "")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email address or password.",
        )

    if not user_doc.get("is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account has been deactivated. Please contact an administrator.",
        )

    settings = get_settings()
    user_id = str(user_doc["_id"])
    now = datetime.now(timezone.utc)
    updated_doc = await update_user_fields(user_id, {"last_login_at": now.isoformat()}) or user_doc

    access_token, jti, _ = create_access_token(
        user_id=user_id,
        email=updated_doc["email"],
        role=updated_doc["role"],
    )

    days = settings.refresh_token_remember_days if payload.remember_me else settings.refresh_token_expire_days
    raw_refresh = generate_secure_token(48)
    refresh_expires = now + timedelta(days=days)
    await store_refresh_token(
        user_id=user_id,
        token_hash=hash_token(raw_refresh),
        jti=jti,
        expires_at=refresh_expires,
        remember_me=payload.remember_me,
    )
    _set_refresh_cookie(response, raw_refresh, max_age_seconds=days * 86400)

    return AuthTokenResponse(
        access_token=access_token,
        expires_in=settings.jwt_access_token_expire_minutes * 60,
        user=UserPublic(**serialize_user(updated_doc)),
    )


@router.post(
    "/refresh",
    response_model=AuthTokenResponse,
    summary="Rotate refresh token and issue a new JWT access token",
)
async def refresh_session(
    response: Response,
    medivision_refresh: Optional[str] = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
):
    if not medivision_refresh:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="No refresh token provided.",
        )

    old_hash = hash_token(medivision_refresh)
    stored = await find_refresh_token(old_hash)
    if not stored:
        _clear_refresh_cookie(response)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token.")

    if stored.get("revoked"):
        # Potential token reuse attack -> revoke all sessions for this user
        await revoke_all_user_refresh_tokens(str(stored["user_id"]))
        _clear_refresh_cookie(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token was already used or revoked. Please log in again.",
        )

    exp_str = stored.get("expires_at", "")
    try:
        exp_dt = datetime.fromisoformat(exp_str)
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
    except Exception:
        exp_dt = datetime.now(timezone.utc) - timedelta(seconds=1)

    if exp_dt <= datetime.now(timezone.utc):
        await revoke_refresh_token(old_hash)
        _clear_refresh_cookie(response)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token expired.")

    user_doc = await find_user_by_id(str(stored["user_id"]))
    if not user_doc or not user_doc.get("is_active", True):
        await revoke_refresh_token(old_hash)
        _clear_refresh_cookie(response)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User unavailable or deactivated.")

    settings = get_settings()
    user_id = str(user_doc["_id"])
    new_access, new_jti, _ = create_access_token(
        user_id=user_id,
        email=user_doc["email"],
        role=user_doc["role"],
    )

    remember_me = bool(stored.get("remember_me", False))
    days = settings.refresh_token_remember_days if remember_me else settings.refresh_token_expire_days
    new_raw_refresh = generate_secure_token(48)
    new_hash = hash_token(new_raw_refresh)

    await revoke_refresh_token(old_hash, replaced_by=new_hash)
    await store_refresh_token(
        user_id=user_id,
        token_hash=new_hash,
        jti=new_jti,
        expires_at=datetime.now(timezone.utc) + timedelta(days=days),
        remember_me=remember_me,
    )
    _set_refresh_cookie(response, new_raw_refresh, max_age_seconds=days * 86400)

    return AuthTokenResponse(
        access_token=new_access,
        expires_in=settings.jwt_access_token_expire_minutes * 60,
        user=UserPublic(**serialize_user(user_doc)),
    )


@router.post("/logout", summary="Logout and revoke current tokens")
async def logout(
    response: Response,
    current_user: dict = Depends(get_current_user),
    medivision_refresh: Optional[str] = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
):
    jti = current_user.get("_jti")
    exp = current_user.get("_exp")
    if jti:
        exp_iso = (
            datetime.fromtimestamp(exp, tz=timezone.utc).isoformat()
            if isinstance(exp, (int, float))
            else datetime.now(timezone.utc).isoformat()
        )
        await revoke_access_jti(jti, exp_iso)

    if medivision_refresh:
        await revoke_refresh_token(hash_token(medivision_refresh))

    _clear_refresh_cookie(response)
    return {"status": "success", "message": "Logged out successfully and session revoked."}


@router.get("/me", response_model=UserPublic, summary="Get currently authenticated user")
async def get_me(current_user: dict = Depends(get_current_user)):
    clean = {k: v for k, v in current_user.items() if not k.startswith("_")}
    return UserPublic(**clean)


@router.post("/forgot-password", summary="Request password reset token and email")
async def forgot_password(payload: ForgotPasswordRequest, request: Request):
    rate_limiter.check(f"forgot:{get_client_ip(request)}", max_requests=6, window_seconds=60)
    settings = get_settings()
    user_doc = await find_user_by_email(payload.email)
    smtp_ready = is_smtp_configured()

    resp = {
        "status": "success",
        "email_configured": smtp_ready,
        "message": (
            "If an account exists for that email, password reset instructions have been processed."
        ),
    }

    if not user_doc:
        if not smtp_ready:
            resp["configuration_note"] = (
                "SMTP is not configured (set SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_FROM in backend/.env)."
            )
        return resp

    raw_token = generate_secure_token(32)
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=settings.password_reset_expire_minutes)
    await store_password_reset_token(
        user_id=str(user_doc["_id"]),
        email=user_doc["email"],
        token_hash=hash_token(raw_token),
        expires_at=expires_at,
    )

    reset_link = f"{settings.frontend_base_url.rstrip('/')}/reset-password?token={raw_token}"
    sent, detail = send_password_reset_email(user_doc["email"], reset_link, user_doc.get("full_name", "User"))
    if not sent:
        resp["configuration_note"] = detail
        # Only expose dev helper token in non-production environments so local testing works without SMTP
        if settings.environment != "production":
            resp["dev_reset_token"] = raw_token
            resp["dev_reset_link"] = reset_link
    return resp


@router.post("/reset-password", summary="Reset password using secure single-use token")
async def reset_password(payload: ResetPasswordRequest, request: Request):
    rate_limiter.check(f"reset:{get_client_ip(request)}", max_requests=10, window_seconds=60)

    t_hash = hash_token(payload.token)
    stored = await find_password_reset_token(t_hash)
    if not stored or stored.get("used"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or already used password reset token.",
        )

    try:
        exp_dt = datetime.fromisoformat(stored.get("expires_at", ""))
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
    except Exception:
        exp_dt = datetime.now(timezone.utc) - timedelta(seconds=1)

    if exp_dt <= datetime.now(timezone.utc):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password reset token has expired. Please request a new link.",
        )

    user_id = str(stored["user_id"])
    new_hash = hash_password(payload.new_password)
    await update_user_fields(user_id, {"password_hash": new_hash})
    await mark_reset_token_used(t_hash)
    # Invalidate all existing refresh tokens for safety
    await revoke_all_user_refresh_tokens(user_id)

    return {"status": "success", "message": "Password reset successfully. Please log in with your new password."}
