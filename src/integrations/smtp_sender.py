"""Optional direct Gmail/SMTP email sender (alternative or companion to n8n email delivery)."""

from __future__ import annotations

from email.message import EmailMessage
import smtplib
from typing import Any, Callable, Optional

from config.settings import get_settings
from src.integrations.n8n_client import (
    N8nConfigError,
    N8nDispatchResult,
    build_n8n_webhook_payload,
)


class DirectSMTPSender:
    """Sends teacher-approved study materials directly over SMTP SSL."""

    def __init__(
        self,
        smtp_host: Optional[str] = None,
        smtp_port: Optional[int] = None,
        smtp_user: Optional[str] = None,
        smtp_password: Optional[str] = None,
        smtp_factory: Optional[Callable[[str, int], Any]] = None,
    ) -> None:
        settings = get_settings()
        self.smtp_host = (smtp_host if smtp_host is not None else settings.smtp_host).strip()
        self.smtp_port = int(smtp_port if smtp_port is not None else settings.smtp_port)
        self.smtp_user = (smtp_user if smtp_user is not None else settings.smtp_user).strip()
        self.smtp_password = smtp_password if smtp_password is not None else settings.smtp_password
        self._smtp_factory = smtp_factory or smtplib.SMTP_SSL

    def send_approved_output(
        self,
        final_output: dict[str, Any],
        recipient: Optional[str] = None,
    ) -> N8nDispatchResult:
        """Validate approval, build MIME message with run_id, and send via SMTP SSL."""
        payload = build_n8n_webhook_payload(final_output, recipient=recipient)

        if not self.smtp_user or self.smtp_user == "your_email@gmail.com":
            raise N8nConfigError("SMTP_USER is not configured.")
        if not self.smtp_password or self.smtp_password in {"your_gmail_app_password", "your_app_password"}:
            raise N8nConfigError("SMTP_PASSWORD is not configured.")

        msg = EmailMessage()
        msg["From"] = self.smtp_user
        msg["To"] = payload["recipient"]
        msg["Subject"] = payload["subject"]
        msg["X-Run-ID"] = payload["run_id"]
        msg.set_content(payload["text_body"])
        msg.add_alternative(payload["html_body"], subtype="html")

        with self._smtp_factory(self.smtp_host, self.smtp_port) as server:
            server.login(self.smtp_user, self.smtp_password)
            server.send_message(msg)

        return N8nDispatchResult(
            status="EMAIL_SENT",
            run_id=payload["run_id"],
            recipient=payload["recipient"],
            subject=payload["subject"],
            http_status=None,
            response_body={"transport": "smtp_ssl", "host": self.smtp_host},
        )
