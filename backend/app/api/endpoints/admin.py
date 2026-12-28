"""
Admin Management & Governance Endpoints (strictly restricted to ADMIN role):
- GET /api/admin/users
- GET /api/admin/statistics
- PUT /api/admin/users/{user_id}/role
- PUT /api/admin/users/{user_id}/status
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.endpoints.models import get_models_status
from app.core.auth_deps import require_roles
from app.db.auth_db import (
    find_user_by_id,
    get_admin_user_stats,
    list_users_paginated,
    revoke_all_user_refresh_tokens,
    serialize_user,
    update_user_fields,
)
from app.db.mongodb import get_active_mongo_engine
from app.schemas.auth import (
    AdminRoleUpdateRequest,
    AdminStatisticsResponse,
    AdminStatusUpdateRequest,
    AdminUsersListResponse,
    UserPublic,
)

router = APIRouter(
    prefix="/admin",
    tags=["Admin Management"],
    dependencies=[Depends(require_roles("ADMIN"))],
)


@router.get("/users", response_model=AdminUsersListResponse, summary="List registered users (paginated)")
async def admin_list_users(
    search: str = "",
    role: str = "",
    is_active: Optional[bool] = None,
    page: int = 1,
    page_size: int = 10,
):
    safe_page = max(1, page)
    safe_size = max(1, min(100, page_size))
    users, total = await list_users_paginated(
        search=search,
        role=role,
        is_active=is_active,
        page=safe_page,
        page_size=safe_size,
    )
    return AdminUsersListResponse(
        total=total,
        page=safe_page,
        page_size=safe_size,
        users=[UserPublic(**u) for u in users],
    )


@router.get("/statistics", response_model=AdminStatisticsResponse, summary="Get system & user statistics")
async def admin_statistics():
    stats = await get_admin_user_stats()
    models_resp = await get_models_status()
    return AdminStatisticsResponse(
        total_users=stats["total_users"],
        active_users=stats["active_users"],
        inactive_users=stats["inactive_users"],
        admin_count=stats["admin_count"],
        researcher_count=stats["researcher_count"],
        standard_user_count=stats["standard_user_count"],
        total_analyses=stats["total_analyses"],
        analyses_by_modality=stats["analyses_by_modality"],
        recent_registrations=[UserPublic(**u) for u in stats["recent_registrations"]],
        system_status=models_resp.system_status,
        database_engine=get_active_mongo_engine(),
        active_models=models_resp.active_trained_count,
        total_models=models_resp.total_models,
    )


@router.put("/users/{user_id}/role", response_model=UserPublic, summary="Update a user's RBAC role")
async def admin_update_user_role(
    user_id: str,
    payload: AdminRoleUpdateRequest,
    admin_user: dict = Depends(require_roles("ADMIN")),
):
    target = await find_user_by_id(user_id)
    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    if str(target["_id"]) == admin_user["id"] and payload.role != "ADMIN":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot revoke their own ADMIN role.",
        )

    updated = await update_user_fields(user_id, {"role": payload.role})
    await revoke_all_user_refresh_tokens(user_id)
    return UserPublic(**serialize_user(updated))


@router.put("/users/{user_id}/status", response_model=UserPublic, summary="Activate or deactivate a user account")
async def admin_update_user_status(
    user_id: str,
    payload: AdminStatusUpdateRequest,
    admin_user: dict = Depends(require_roles("ADMIN")),
):
    target = await find_user_by_id(user_id)
    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    if str(target["_id"]) == admin_user["id"] and not payload.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot deactivate their own account.",
        )

    updated = await update_user_fields(user_id, {"is_active": payload.is_active})
    if not payload.is_active:
        await revoke_all_user_refresh_tokens(user_id)
    return UserPublic(**serialize_user(updated))
