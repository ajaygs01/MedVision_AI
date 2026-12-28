"""
User Profile & Account Management Endpoints (authenticated user only):
- GET  /api/users/profile
- PUT  /api/users/profile
- POST /api/users/avatar
- PUT  /api/users/change-password
"""

import base64
import io
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from PIL import Image

from app.core.auth_deps import get_current_user
from app.core.security import hash_password, verify_password
from app.db.auth_db import (
    find_user_by_id,
    revoke_all_user_refresh_tokens,
    serialize_user,
    update_user_fields,
)
from app.schemas.auth import ChangePasswordRequest, ProfileUpdateRequest, UserPublic

router = APIRouter(prefix="/users", tags=["User Profile"])

ALLOWED_AVATAR_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
MAX_AVATAR_BYTES = 2 * 1024 * 1024  # 2 MB


@router.get("/profile", response_model=UserPublic, summary="Get authenticated user profile")
async def get_profile(current_user: dict = Depends(get_current_user)):
    clean = {k: v for k, v in current_user.items() if not k.startswith("_")}
    return UserPublic(**clean)


@router.put("/profile", response_model=UserPublic, summary="Update authenticated user profile")
async def update_profile(payload: ProfileUpdateRequest, current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    updated = await update_user_fields(
        user_id,
        {
            "full_name": payload.full_name.strip(),
            "phone": payload.phone.strip() if payload.phone else None,
        },
    )
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return UserPublic(**serialize_user(updated))


@router.post("/avatar", response_model=UserPublic, summary="Upload or replace profile avatar image")
async def upload_avatar(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    if file.content_type not in ALLOWED_AVATAR_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported avatar format. Allowed: JPEG, PNG, WebP.",
        )

    raw = await file.read()
    if not raw or len(raw) > MAX_AVATAR_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Avatar image must be non-empty and under 2 MB.",
        )

    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img.thumbnail((256, 256), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        data_url = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"
    except Exception:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or corrupted image file.")

    updated = await update_user_fields(current_user["id"], {"avatar_url": data_url})
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return UserPublic(**serialize_user(updated))


@router.put("/change-password", summary="Change password for authenticated user")
async def change_password(payload: ChangePasswordRequest, current_user: dict = Depends(get_current_user)):
    user_doc = await find_user_by_id(current_user["id"])
    if not user_doc or not verify_password(payload.current_password, user_doc.get("password_hash", "")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )

    await update_user_fields(current_user["id"], {"password_hash": hash_password(payload.new_password)})
    await revoke_all_user_refresh_tokens(current_user["id"])
    return {"status": "success", "message": "Password changed successfully. Other sessions have been revoked."}
