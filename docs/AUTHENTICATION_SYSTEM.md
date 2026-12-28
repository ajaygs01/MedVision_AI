# MediVision-AI Authentication & User Management System

**Date:** 2026-12-27  
**Status:** Implemented & Tested  
**Stack:** FastAPI · MongoDB (Atlas + Local fallback) · bcrypt · PyJWT · React Router v7 · TypeScript

---

## 1. Architecture Overview

- **Password Hashing:** `bcrypt` (cost factor 12) — plaintext passwords are never stored or returned.
- **Access Tokens:** Short-lived HS256 JWT (`30 min` default) containing `sub`, `email`, `role`, `jti`, `iat`, `exp`.
- **Refresh Tokens:** CSPRNG 48-byte tokens stored as **SHA-256 hashes** in MongoDB `refresh_tokens`, delivered via **HTTP-only `SameSite=Lax` cookie** (`medivision_refresh`, `path=/api/auth`, `Secure` in production), rotated on every refresh. Reuse of a revoked refresh token invalidates all sessions for that user.
- **Logout Revocation:** Access token `jti` is recorded in `revoked_access_tokens` for immediate revocation, refresh token is marked revoked, and cookie is cleared.
- **Rate Limiting:** In-memory sliding-window limiter on `/login`, `/register`, `/forgot-password`, and `/reset-password`.
- **Password Reset:** Single-use SHA-256-hashed tokens expiring in 60 min (`password_reset_tokens`). Uses SMTP when `SMTP_HOST`, `SMTP_USER`, and `SMTP_PASSWORD` are configured. In non-production dev mode without SMTP, returns explicit configuration guidance plus a `dev_reset_token` helper; never leaks tokens in production.

---

## 2. Role-Based Access Control (RBAC)

Enforced strictly in the **FastAPI backend** (`require_roles(...)`) and mirrored in React Router (`<ProtectedRoute>`):

| Role | Permissions | Public Registration |
|---|---|---|
| `USER` | AI prediction modules, profile management, personal history, PDF reports | ✅ Allowed |
| `RESEARCHER` | All permitted AI analysis modules, evaluation dashboard, RAG assistant, personal history & reports | ✅ Allowed |
| `ADMIN` | All above + `/api/admin/*` user management, role/status updates, statistics, `/api/system/diagnostics`, full audit history | ❌ Blocked (`403`/`422`) |

---

## 3. MongoDB Collections

- `users`: `{ _id, full_name, email (unique), phone, password_hash, role, is_active, avatar_url, terms_accepted_at, created_at, updated_at, last_login_at }`
- `refresh_tokens`: `{ user_id, token_hash (unique), jti, expires_at, remember_me, revoked, revoked_at, replaced_by, created_at }`
- `revoked_access_tokens`: `{ jti (unique), expires_at, revoked_at }`
- `password_reset_tokens`: `{ user_id, email, token_hash (unique), expires_at, used, created_at }`
- `analysis_history`: existing collection extended with `{ user_id, user_role, analysis_type, model_version }`

---

## 4. API Endpoints

| Method & Path | Auth | Purpose |
|---|---|---|
| `POST /api/auth/register` | Public (rate-limited) | Register `USER` or `RESEARCHER` (never `ADMIN`) |
| `POST /api/auth/login` | Public (rate-limited) | Issue JWT + HTTP-only refresh cookie |
| `POST /api/auth/refresh` | Refresh cookie | Rotate refresh token & issue new JWT |
| `POST /api/auth/logout` | Bearer | Revoke JWT JTI + refresh token + clear cookie |
| `GET /api/auth/me` | Bearer | Fetch current user |
| `POST /api/auth/forgot-password` | Public (rate-limited) | Generate reset token & send SMTP email if configured |
| `POST /api/auth/reset-password` | Public (rate-limited) | Validate single-use token, update password, revoke sessions |
| `GET /api/users/profile` | Bearer | Read profile |
| `PUT /api/users/profile` | Bearer | Update full name & phone |
| `POST /api/users/avatar` | Bearer | Upload JPEG/PNG/WebP avatar (max 2 MB, resized to 256px) |
| `PUT /api/users/change-password` | Bearer | Verify current password, update hash, revoke other sessions |
| `GET /api/history` | Bearer | List current user's analyses (ADMIN sees all); omits heavy raw image blobs by default |
| `GET /api/history/{analysis_id}` | Bearer (owner or ADMIN) | Fetch single analysis record (`403` for other users) |
| `DELETE /api/history/{analysis_id}` | Bearer (owner or ADMIN) | Delete single analysis record (`403` for other users) |
| `GET /api/admin/users` | `ADMIN` | Search, filter (role/status), paginate registered users |
| `GET /api/admin/statistics` | `ADMIN` | User counts, modality counts, model/DB status |
| `PUT /api/admin/users/{user_id}/role` | `ADMIN` | Update user role (self-demotion blocked) |
| `PUT /api/admin/users/{user_id}/status` | `ADMIN` | Activate/deactivate account (self-deactivation blocked) |
| `GET /api/system/diagnostics` | `ADMIN` | Live runtime/DB/artifact diagnostics (no secrets exposed) |

---

## 5. Environment Variables (`backend/.env`)

```ini
# Required in production
JWT_SECRET_KEY=replace-with-long-random-secret
ENVIRONMENT=development
AUTH_COOKIE_SECURE=false
FRONTEND_BASE_URL=http://localhost:5173

# Token lifetimes
JWT_ACCESS_TOKEN_EXPIRE_MINUTES=30
REFRESH_TOKEN_EXPIRE_DAYS=7
REFRESH_TOKEN_REMEMBER_DAYS=30
PASSWORD_RESET_EXPIRE_MINUTES=60

# Optional SMTP email configuration for password reset delivery
SMTP_HOST=
SMTP_PORT=587
SMTP_USER=
SMTP_PASSWORD=
SMTP_FROM=
SMTP_USE_TLS=true
```

---

## 6. Creating an Admin Account

Public registration strictly prevents `ADMIN` creation. Use the secure CLI script:

```powershell
cd C:\Users\gsaja\OneDrive\Desktop\MediVision-AI\backend
.\.venv\Scripts\python.exe scripts/create_admin.py --email admin@medivision.ai --name "System Admin"
```

---

## 7. Frontend Pages & Routes

- `/login` — Login Page (`LoginPage.tsx`)
- `/register` — Registration Page (`RegisterPage.tsx`)
- `/forgot-password` — Forgot Password (`ForgotPasswordPage.tsx`)
- `/reset-password` — Reset Password (`ResetPasswordPage.tsx`)
- `/` — Personalized Protected Dashboard & AI Workbenches
- `/profile` — User Profile, Avatar Upload, Change Password (`ProfilePage.tsx`)
- `/admin` — Admin Governance Dashboard & User Management (`AdminDashboardPage.tsx`, `ADMIN` only)
