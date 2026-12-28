"""
Private, User-Scoped Analysis History API:
- GET    /api/history              (authenticated user's own analyses; ADMIN sees all or filtered)
- GET    /api/history/{analysis_id} (strict ownership enforcement -> 403 for other users)
- DELETE /api/history/{analysis_id} (strict ownership enforcement)
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.auth_deps import get_current_user
from app.db.mongodb import (
    count_prediction_history,
    delete_prediction_by_id,
    get_prediction_by_id,
    get_prediction_history,
)

router = APIRouter(prefix="/history", tags=["Private Analysis History"])


@router.get("", summary="List current user's analysis history")
async def list_my_history(
    modality: Optional[str] = None,
    limit: int = 50,
    skip: int = 0,
    include_previews: bool = False,
    current_user: dict = Depends(get_current_user),
):
    is_admin = str(current_user.get("role", "")).upper() == "ADMIN"
    owner_filter = None if is_admin else current_user["id"]

    capped_limit = max(1, min(100, limit))
    items = await get_prediction_history(
        limit=capped_limit,
        skip=max(0, skip),
        user_id=owner_filter,
        modality=modality,
    )
    total = await count_prediction_history(user_id=owner_filter, modality=modality)

    if not include_previews:
        # Privacy & payload hygiene: omit heavy raw image blobs on list summaries
        cleaned = []
        for r in items:
            row = dict(r)
            row["has_preview"] = bool(row.get("image_preview") or row.get("gradcam_preview"))
            row.pop("image_preview", None)
            row.pop("gradcam_preview", None)
            row.pop("heatmap_preview", None)
            cleaned.append(row)
        items = cleaned

    return {
        "total": total,
        "skip": max(0, skip),
        "limit": capped_limit,
        "records": items,
    }


@router.get("/{analysis_id}", summary="Get a single analysis record (owner or ADMIN only)")
async def get_single_history(
    analysis_id: str,
    current_user: dict = Depends(get_current_user),
):
    record = await get_prediction_by_id(analysis_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")

    is_admin = str(current_user.get("role", "")).upper() == "ADMIN"
    if not is_admin and record.get("user_id") != current_user["id"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you can only view your own analysis records.",
        )

    return record


@router.delete("/{analysis_id}", summary="Delete a single analysis record (owner or ADMIN only)")
async def delete_single_history(
    analysis_id: str,
    current_user: dict = Depends(get_current_user),
):
    record = await get_prediction_by_id(analysis_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")

    is_admin = str(current_user.get("role", "")).upper() == "ADMIN"
    if not is_admin and record.get("user_id") != current_user["id"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you can only delete your own analysis records.",
        )

    deleted = await delete_prediction_by_id(analysis_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to delete record.")
    return {"status": "success", "deleted_id": analysis_id}
