"""
Email delivery service for password reset flows.
Uses SMTP when SMTP_HOST, SMTP_USER, and SMTP_PASSWORD are configured in environment.
Never exposes fake 'sent' confirmations without reporting SMTP configuration status.
"""

import logging
import smtplib
from email.message import EmailMessage
from typing import Tuple

from app.core.config import get_settings

logger = logging.getLogger("medivision.services.email")


def is_smtp_configured() -> bool:
    s = get_settings()
    return bool(s.smtp_host and s.smtp_user and s.smtp_password)


def send_password_reset_email(to_email: str, reset_link: str, user_name: str = "Researcher") -> Tuple[bool, str]:
    settings = get_settings()
    if not is_smtp_configured():
        logger.warning(
            "[EmailService] SMTP not configured (set SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_FROM). "
            f"Reset link generated for {to_email}: {reset_link}"
        )
        return False, "SMTP email provider is not configured (set SMTP_HOST, SMTP_USER, SMTP_PASSWORD, SMTP_FROM in .env)."

    try:
        msg = EmailMessage()
        msg["Subject"] = "MediVision AI — Password Reset Request"
        msg["From"] = settings.smtp_from or settings.smtp_user
        msg["To"] = to_email
        msg.set_content(
            f"Hello {user_name},\n\n"
            "We received a request to reset your MediVision AI password.\n"
            f"Use the secure link below (valid for {settings.password_reset_expire_minutes} minutes):\n\n"
            f"{reset_link}\n\n"
            "If you did not request this, you can safely ignore this email.\n\n"
            "— MediVision AI Security Team"
        )

        if settings.smtp_use_tls:
            with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as server:
                server.starttls()
                server.login(settings.smtp_user, settings.smtp_password)
                server.send_message(msg)
        else:
            with smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, timeout=10) as server:
                server.login(settings.smtp_user, settings.smtp_password)
                server.send_message(msg)

        logger.info(f"[EmailService] Password reset email sent to {to_email}.")
        return True, "Password reset email sent."
    except Exception as exc:
        logger.error(f"[EmailService] Failed to send password reset email: {exc}")
        return False, f"Failed to send email via SMTP: {str(exc)}"
