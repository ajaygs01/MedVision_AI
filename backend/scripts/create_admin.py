"""
Secure CLI script to create or promote an ADMIN account in MediVision-AI.
Public registration strictly forbids ADMIN creation; run this script locally instead:

  cd backend
  .\\.venv\\Scripts\\python.exe scripts/create_admin.py --email admin@medivision.ai --name "System Admin"
"""

import argparse
import asyncio
import getpass
import sys
from pathlib import Path

_backend_dir = Path(__file__).resolve().parents[1]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))

from app.core.security import hash_password
from app.db.auth_db import create_user, ensure_auth_indexes, find_user_by_email, update_user_fields
from app.db.mongodb import check_mongo_connection, close_mongo_connection


async def _run(email: str, name: str, password: str) -> None:
    ok, details = await check_mongo_connection()
    if not ok:
        print(f"[ERROR] Cannot connect to MongoDB: {details}")
        sys.exit(1)

    await ensure_auth_indexes()
    existing = await find_user_by_email(email)
    if existing:
        updates = {"role": "ADMIN", "is_active": True}
        if password:
            updates["password_hash"] = hash_password(password)
        await update_user_fields(str(existing["_id"]), updates)
        print(f"[SUCCESS] Promoted existing user '{email}' to ADMIN.")
    else:
        if len(password) < 8:
            print("[ERROR] Password must be at least 8 characters.")
            sys.exit(1)
        await create_user(
            full_name=name,
            email=email,
            password_hash=hash_password(password),
            role="ADMIN",
            terms_accepted=True,
        )
        print(f"[SUCCESS] Created new ADMIN account: {email}")

    await close_mongo_connection()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or promote a MediVision-AI ADMIN account")
    parser.add_argument("--email", required=True, help="Admin email address")
    parser.add_argument("--name", default="MediVision Administrator", help="Admin full name")
    parser.add_argument("--password", default="", help="Admin password (prompted securely if omitted)")
    args = parser.parse_args()

    pwd = args.password
    if not pwd:
        pwd = getpass.getpass("Enter ADMIN password (min 8 chars, upper/lower/digit): ")
        confirm = getpass.getpass("Confirm ADMIN password: ")
        if pwd != confirm:
            print("[ERROR] Passwords do not match.")
            sys.exit(1)

    asyncio.run(_run(args.email, args.name, pwd))


if __name__ == "__main__":
    main()
