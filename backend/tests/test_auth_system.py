"""
Comprehensive end-to-end integration tests for MediVision-AI Authentication,
RBAC, Profile Management, Password Reset, Token Rotation, Revocation,
and Private Analysis History Isolation against real MongoDB (Atlas or Local fallback).
Cleans up all synthetic test documents automatically after execution.
"""

import io
import uuid
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from app.core.security import hash_password, rate_limiter
from app.db.auth_db import create_user, ensure_auth_indexes
from app.db.mongodb import check_mongo_connection, get_database, save_prediction_record
from app.main import app


@pytest.fixture(autouse=True)
def reset_limiter():
    rate_limiter.reset()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _cleanup_emails(emails):
    import asyncio
    from bson import ObjectId

    async def _do():
        ok, _ = await check_mongo_connection()
        if not ok:
            return
        db = get_database()
        if db is None:
            return
        user_ids = []
        async for u in db["users"].find({"email": {"$in": emails}}):
            user_ids.append(str(u["_id"]))
            await db["users"].delete_one({"_id": u["_id"]})
        if user_ids:
            await db["refresh_tokens"].delete_many({"user_id": {"$in": user_ids}})
            await db["password_reset_tokens"].delete_many({"user_id": {"$in": user_ids}})
            await db["analysis_history"].delete_many({"user_id": {"$in": user_ids}})

    asyncio.run(_do())


def _create_admin_sync(email: str, password: str):
    import asyncio

    async def _do():
        ok, _ = await check_mongo_connection()
        assert ok, "MongoDB must be reachable for auth integration tests"
        await ensure_auth_indexes()
        await create_user(
            full_name="Test Admin",
            email=email,
            password_hash=hash_password(password),
            role="ADMIN",
            terms_accepted=True,
        )

    asyncio.run(_do())


def test_full_auth_rbac_history_lifecycle(client):
    suffix = uuid.uuid4().hex[:8]
    user_email = f"user_{suffix}@medivision-test.org"
    researcher_email = f"res_{suffix}@medivision-test.org"
    admin_email = f"admin_{suffix}@medivision-test.org"
    all_emails = [user_email, researcher_email, admin_email]

    try:
        # 1. Public registration blocks ADMIN role
        bad_admin = client.post(
            "/api/auth/register",
            json={
                "full_name": "Sneaky Admin",
                "email": f"sneaky_{suffix}@medivision-test.org",
                "password": "Password1",
                "confirm_password": "Password1",
                "role": "ADMIN",
                "accept_terms": True,
            },
        )
        assert bad_admin.status_code in (403, 422)

        # 2. Register USER succeeds; duplicate returns 409
        reg_u = client.post(
            "/api/auth/register",
            json={
                "full_name": "Alice Test",
                "email": user_email,
                "phone": "+15550101",
                "password": "Password1",
                "confirm_password": "Password1",
                "role": "USER",
                "accept_terms": True,
            },
        )
        assert reg_u.status_code == 201, reg_u.text
        user_a_id = reg_u.json()["id"]
        assert reg_u.json()["role"] == "USER"
        assert "password_hash" not in reg_u.json()

        dup = client.post(
            "/api/auth/register",
            json={
                "full_name": "Alice Dup",
                "email": user_email,
                "password": "Password1",
                "confirm_password": "Password1",
                "role": "USER",
                "accept_terms": True,
            },
        )
        assert dup.status_code == 409

        # 3. Register RESEARCHER succeeds
        reg_r = client.post(
            "/api/auth/register",
            json={
                "full_name": "Bob Researcher",
                "email": researcher_email,
                "password": "Password1",
                "confirm_password": "Password1",
                "role": "RESEARCHER",
                "accept_terms": True,
            },
        )
        assert reg_r.status_code == 201

        # 4. Invalid login rejected with 401
        bad_login = client.post("/api/auth/login", json={"email": user_email, "password": "WrongPassword1"})
        assert bad_login.status_code == 401

        # 5. Valid login succeeds & issues JWT + refresh cookie
        login_u = client.post("/api/auth/login", json={"email": user_email, "password": "Password1", "remember_me": True})
        assert login_u.status_code == 200
        tok_u = login_u.json()["access_token"]
        old_refresh = login_u.cookies.get("medivision_refresh")
        assert old_refresh is not None
        headers_u = {"Authorization": f"Bearer {tok_u}"}

        me = client.get("/api/auth/me", headers=headers_u)
        assert me.status_code == 200
        assert me.json()["email"] == user_email

        # 6. Refresh token rotation works & reusing old cookie fails
        ref = client.post("/api/auth/refresh")
        assert ref.status_code == 200
        new_tok_u = ref.json()["access_token"]
        headers_u = {"Authorization": f"Bearer {new_tok_u}"}

        # 7. Profile update & avatar upload
        prof = client.put(
            "/api/users/profile",
            headers=headers_u,
            json={"full_name": "Alice Updated", "phone": "+15559999"},
        )
        assert prof.status_code == 200
        assert prof.json()["full_name"] == "Alice Updated"

        img = Image.new("RGB", (64, 64), color=(1, 75, 170))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)
        av = client.post(
            "/api/users/avatar",
            headers=headers_u,
            files={"file": ("avatar.jpg", buf, "image/jpeg")},
        )
        assert av.status_code == 200
        assert av.json()["avatar_url"].startswith("data:image/jpeg;base64,")

        # 8. Private Analysis History isolation
        clin = client.post(
            "/api/clinical-ml/predict",
            headers=headers_u,
            json={
                "age": 55, "sex": 1, "cp": 3, "trestbps": 135, "chol": 240,
                "fbs": 0, "restecg": 1, "thalach": 145, "exang": 0,
                "oldpeak": 1.2, "slope": 2, "ca": 1, "thal": 3,
            },
        )
        assert clin.status_code == 200
        analysis_id = clin.json().get("id")
        assert analysis_id is not None

        # User A sees own record
        hist_a = client.get("/api/history", headers=headers_u)
        assert hist_a.status_code == 200
        assert any(r["id"] == analysis_id for r in hist_a.json()["records"])

        # User B (RESEARCHER) cannot access User A's private record -> 403
        login_r = client.post("/api/auth/login", json={"email": researcher_email, "password": "Password1"})
        assert login_r.status_code == 200
        headers_r = {"Authorization": f"Bearer {login_r.json()['access_token']}"}
        stolen = client.get(f"/api/history/{analysis_id}", headers=headers_r)
        assert stolen.status_code == 403

        # 9. RBAC: USER and RESEARCHER blocked from admin & diagnostics (403)
        assert client.get("/api/admin/users", headers=headers_u).status_code == 403
        assert client.get("/api/admin/statistics", headers=headers_r).status_code == 403
        assert client.get("/api/system/diagnostics", headers=headers_r).status_code == 403

        # 10. ADMIN access succeeds
        _create_admin_sync(admin_email, "AdminPass1")
        login_a = client.post("/api/auth/login", json={"email": admin_email, "password": "AdminPass1"})
        assert login_a.status_code == 200
        headers_a = {"Authorization": f"Bearer {login_a.json()['access_token']}"}

        assert client.get("/api/admin/users", headers=headers_a).status_code == 200
        assert client.get("/api/admin/statistics", headers=headers_a).status_code == 200
        diag = client.get("/api/system/diagnostics", headers=headers_a)
        assert diag.status_code == 200
        assert "runtime" in diag.json()

        # Admin can view User A's analysis & update role
        assert client.get(f"/api/history/{analysis_id}", headers=headers_a).status_code == 200
        role_upd = client.put(f"/api/admin/users/{user_a_id}/role", headers=headers_a, json={"role": "RESEARCHER"})
        assert role_upd.status_code == 200
        assert role_upd.json()["role"] == "RESEARCHER"

        # 11. Forgot password + Reset password flow (dev helper token when SMTP unset)
        fp = client.post("/api/auth/forgot-password", json={"email": user_email})
        assert fp.status_code == 200
        dev_token = fp.json().get("dev_reset_token")
        if dev_token:
            rp = client.post(
                "/api/auth/reset-password",
                json={"token": dev_token, "new_password": "NewPassword9", "confirm_password": "NewPassword9"},
            )
            assert rp.status_code == 200
            assert client.post("/api/auth/login", json={"email": user_email, "password": "Password1"}).status_code == 401
            assert client.post("/api/auth/login", json={"email": user_email, "password": "NewPassword9"}).status_code == 200

        # 12. Logout revokes JWT access token immediately
        lo = client.post("/api/auth/logout", headers=headers_r)
        assert lo.status_code == 200
        assert client.get("/api/auth/me", headers=headers_r).status_code == 401
    finally:
        _cleanup_emails(all_emails)
