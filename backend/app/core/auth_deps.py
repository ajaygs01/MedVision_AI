"""
FastAPI authentication and Role-Based Access Control (RBAC) dependencies.
"""

from typing import Any, Callable, Dict, Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.security import decode_access_token
from app.db.auth_db import find_user_by_id, is_access_jti_revoked, serialize_user

bearer_scheme = HTTPBearer(auto_error=False)


async def _resolve_user_from_credentials(
    credentials: Optional[HTTPAuthorizationCredentials],
    required: bool = True,
) -> Optional[Dict[str, Any]]:
    if not credentials or not credentials.credentials:
        if required:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return None

    payload = decode_access_token(credentials.credentials)
    jti = payload.get("jti", "")
    try:
        if await is_access_jti_revoked(jti):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token has been revoked. Please log in again.",
            )
        user_doc = await find_user_by_id(str(payload["sub"]))
    except HTTPException:
        raise
    except Exception:
        if required:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication database is temporarily unavailable.",
            )
        return None

    if not user_doc:
        if required:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account not found.",
            )
        return None

    if not user_doc.get("is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated. Contact an administrator.",
        )

    user = serialize_user(user_doc)
    user["_jti"] = jti
    user["_exp"] = payload.get("exp")
    return user


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Dict[str, Any]:
    user = await _resolve_user_from_credentials(credentials, required=True)
    assert user is not None
    return user


async def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Optional[Dict[str, Any]]:
    try:
        return await _resolve_user_from_credentials(credentials, required=False)
    except HTTPException:
        return None


def require_roles(*allowed_roles: str) -> Callable:
    allowed = {r.upper() for r in allowed_roles}

    async def _checker(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        role = str(current_user.get("role", "")).upper()
        if role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required role: {', '.join(sorted(allowed))}.",
            )
        return current_user

    return _checker


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
