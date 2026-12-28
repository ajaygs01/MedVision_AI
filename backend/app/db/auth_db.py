"""
MongoDB repository layer for Users, Refresh Tokens, Revoked Access Tokens,
and Password Reset Tokens. Works seamlessly with Atlas OR Local MongoDB fallback.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from bson import ObjectId

from app.db.mongodb import get_database

logger = logging.getLogger("medivision.db.auth")


def serialize_user(doc: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(doc.get("_id", doc.get("id", ""))),
        "full_name": doc.get("full_name", ""),
        "email": doc.get("email", ""),
        "phone": doc.get("phone"),
        "role": doc.get("role", "USER"),
        "is_active": bool(doc.get("is_active", True)),
        "avatar_url": doc.get("avatar_url"),
        "created_at": doc.get("created_at", ""),
        "updated_at": doc.get("updated_at"),
        "last_login_at": doc.get("last_login_at"),
    }


def _require_db():
    db = get_database()
    if db is None:
        raise RuntimeError("Database connection is unavailable. Ensure MongoDB is running.")
    return db


async def ensure_auth_indexes() -> None:
    try:
        db = get_database()
        if db is None:
            return
        await db["users"].create_index("email", unique=True)
        await db["refresh_tokens"].create_index("token_hash", unique=True)
        await db["refresh_tokens"].create_index("user_id")
        await db["revoked_access_tokens"].create_index("jti", unique=True)
        await db["password_reset_tokens"].create_index("token_hash", unique=True)
        await db["analysis_history"].create_index([("user_id", 1), ("timestamp", -1)])
        logger.info("MongoDB auth & history indexes ensured.")
    except Exception as exc:
        logger.warning(f"Could not ensure MongoDB auth indexes: {exc}")


async def find_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    db = _require_db()
    return await db["users"].find_one({"email": email.strip().lower()})


async def find_user_by_id(user_id: str) -> Optional[Dict[str, Any]]:
    db = _require_db()
    try:
        oid = ObjectId(user_id)
    except Exception:
        return None
    return await db["users"].find_one({"_id": oid})


async def create_user(
    full_name: str,
    email: str,
    password_hash: str,
    role: str = "USER",
    phone: Optional[str] = None,
    terms_accepted: bool = True,
) -> Dict[str, Any]:
    db = _require_db()
    now = datetime.now(timezone.utc).isoformat()
    doc = {
        "full_name": full_name.strip(),
        "email": email.strip().lower(),
        "phone": phone.strip() if phone else None,
        "password_hash": password_hash,
        "role": role,
        "is_active": True,
        "avatar_url": None,
        "terms_accepted_at": now if terms_accepted else None,
        "created_at": now,
        "updated_at": now,
        "last_login_at": None,
    }
    res = await db["users"].insert_one(doc)
    doc["_id"] = res.inserted_id
    return doc


async def update_user_fields(user_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    db = _require_db()
    try:
        oid = ObjectId(user_id)
    except Exception:
        return None
    payload = dict(updates)
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    await db["users"].update_one({"_id": oid}, {"$set": payload})
    return await db["users"].find_one({"_id": oid})


async def store_refresh_token(
    user_id: str,
    token_hash: str,
    jti: str,
    expires_at: datetime,
    remember_me: bool = False,
) -> None:
    db = _require_db()
    await db["refresh_tokens"].insert_one({
        "user_id": user_id,
        "token_hash": token_hash,
        "jti": jti,
        "expires_at": expires_at.isoformat(),
        "remember_me": remember_me,
        "revoked": False,
        "revoked_at": None,
        "replaced_by": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })


async def find_refresh_token(token_hash: str) -> Optional[Dict[str, Any]]:
    db = _require_db()
    return await db["refresh_tokens"].find_one({"token_hash": token_hash})


async def revoke_refresh_token(token_hash: str, replaced_by: Optional[str] = None) -> None:
    db = _require_db()
    await db["refresh_tokens"].update_one(
        {"token_hash": token_hash},
        {
            "$set": {
                "revoked": True,
                "revoked_at": datetime.now(timezone.utc).isoformat(),
                "replaced_by": replaced_by,
            }
        },
    )


async def revoke_all_user_refresh_tokens(user_id: str) -> None:
    db = _require_db()
    await db["refresh_tokens"].update_many(
        {"user_id": user_id, "revoked": False},
        {"$set": {"revoked": True, "revoked_at": datetime.now(timezone.utc).isoformat()}},
    )


async def revoke_access_jti(jti: str, expires_at_iso: str) -> None:
    db = _require_db()
    await db["revoked_access_tokens"].update_one(
        {"jti": jti},
        {
            "$set": {
                "jti": jti,
                "expires_at": expires_at_iso,
                "revoked_at": datetime.now(timezone.utc).isoformat(),
            }
        },
        upsert=True,
    )


async def is_access_jti_revoked(jti: str) -> bool:
    db = _require_db()
    doc = await db["revoked_access_tokens"].find_one({"jti": jti})
    return doc is not None


async def store_password_reset_token(
    user_id: str,
    email: str,
    token_hash: str,
    expires_at: datetime,
) -> None:
    db = _require_db()
    # Invalidate prior unused reset tokens for this user
    await db["password_reset_tokens"].update_many(
        {"user_id": user_id, "used": False},
        {"$set": {"used": True}},
    )
    await db["password_reset_tokens"].insert_one({
        "user_id": user_id,
        "email": email.strip().lower(),
        "token_hash": token_hash,
        "expires_at": expires_at.isoformat(),
        "used": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })


async def find_password_reset_token(token_hash: str) -> Optional[Dict[str, Any]]:
    db = _require_db()
    return await db["password_reset_tokens"].find_one({"token_hash": token_hash})


async def mark_reset_token_used(token_hash: str) -> None:
    db = _require_db()
    await db["password_reset_tokens"].update_one(
        {"token_hash": token_hash},
        {"$set": {"used": True, "used_at": datetime.now(timezone.utc).isoformat()}},
    )


async def list_users_paginated(
    search: str = "",
    role: str = "",
    is_active: Optional[bool] = None,
    page: int = 1,
    page_size: int = 10,
) -> Tuple[List[Dict[str, Any]], int]:
    db = _require_db()
    query: Dict[str, Any] = {}
    if search and search.strip():
        pattern = search.strip()
        query["$or"] = [
            {"full_name": {"$regex": pattern, "$options": "i"}},
            {"email": {"$regex": pattern, "$options": "i"}},
        ]
    if role and role.upper() in {"USER", "RESEARCHER", "ADMIN"}:
        query["role"] = role.upper()
    if is_active is not None:
        query["is_active"] = is_active

    total = await db["users"].count_documents(query)
    skip = max(0, (page - 1) * page_size)
    cursor = db["users"].find(query).sort("created_at", -1).skip(skip).limit(page_size)
    items = []
    async for doc in cursor:
        items.append(serialize_user(doc))
    return items, int(total)


async def get_admin_user_stats() -> Dict[str, Any]:
    db = _require_db()
    users_col = db["users"]
    hist_col = db["analysis_history"]

    total_users = await users_col.count_documents({})
    active_users = await users_col.count_documents({"is_active": True})
    inactive_users = total_users - active_users
    admin_count = await users_col.count_documents({"role": "ADMIN"})
    researcher_count = await users_col.count_documents({"role": "RESEARCHER"})
    standard_user_count = await users_col.count_documents({"role": "USER"})

    recent_cursor = users_col.find({}).sort("created_at", -1).limit(5)
    recent_registrations = [serialize_user(doc) async for doc in recent_cursor]

    total_analyses = await hist_col.count_documents({})
    pipeline = [
        {"$group": {"_id": {"$ifNull": ["$modality", "unknown"]}, "count": {"$sum": 1}}}
    ]
    by_modality: Dict[str, int] = {}
    async for row in hist_col.aggregate(pipeline):
        by_modality[str(row["_id"])] = int(row["count"])

    return {
        "total_users": int(total_users),
        "active_users": int(active_users),
        "inactive_users": int(inactive_users),
        "admin_count": int(admin_count),
        "researcher_count": int(researcher_count),
        "standard_user_count": int(standard_user_count),
        "total_analyses": int(total_analyses),
        "analyses_by_modality": by_modality,
        "recent_registrations": recent_registrations,
    }
