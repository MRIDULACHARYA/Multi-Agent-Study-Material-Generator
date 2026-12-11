"""Real IMAP inbox receipt verifier confirming email arrival by unique run_id."""

from __future__ import annotations

from datetime import datetime, timezone
import email
from email.header import decode_header
from email.message import Message
import imaplib
import time
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from config.settings import get_settings

EmailVerificationStatus = Literal["EMAIL_RECEIVED", "EMAIL_VERIFICATION_FAILED"]


class EmailVerificationResult(BaseModel):
    """Structured result of checking the recipient inbox via IMAP."""

    status: EmailVerificationStatus
    run_id: str
    recipient: str = ""
    matched_uid: str = ""
    matched_subject: str = ""
    matched_date: str = ""
    attempts: int = 0
    checked_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    details: str = ""


def _decode_mime_header(raw_header: Optional[str]) -> str:
    """Decode RFC 2047 encoded email headers safely."""
    if not raw_header:
        return ""
    parts: list[str] = []
    for chunk, encoding in decode_header(raw_header):
        if isinstance(chunk, bytes):
            parts.append(chunk.decode(encoding or "utf-8", errors="replace"))
        else:
            parts.append(str(chunk))
    return "".join(parts)


def _extract_email_text(msg: Message) -> str:
    """Extract concatenated text/plain and text/html payload text from an email Message."""
    chunks: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition", "")).lower()
            if ctype in {"text/plain", "text/html"} and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload is not None:
                    charset = part.get_content_charset() or "utf-8"
                    chunks.append(payload.decode(charset, errors="replace"))
    else:
        payload = msg.get_payload(decode=True)
        if payload is not None:
            charset = msg.get_content_charset() or "utf-8"
            chunks.append(payload.decode(charset, errors="replace"))
    return "\n".join(chunks)


class IMAPEmailVerifier:
    """Polls an IMAP inbox over SSL to verify delivery of an email matching run_id."""

    def __init__(
        self,
        imap_host: Optional[str] = None,
        imap_port: Optional[int] = None,
        imap_user: Optional[str] = None,
        imap_password: Optional[str] = None,
        folder: Optional[str] = None,
        imap_factory: Optional[Callable[[str, int], Any]] = None,
    ) -> None:
        settings = get_settings()
        self.imap_host = (imap_host if imap_host is not None else settings.imap_host).strip()
        self.imap_port = int(imap_port if imap_port is not None else settings.imap_port)
        self.imap_user = (imap_user if imap_user is not None else settings.imap_user).strip()
        self.imap_password = imap_password if imap_password is not None else settings.imap_password
        self.folder = (folder if folder is not None else settings.imap_folder).strip() or "INBOX"
        self._imap_factory = imap_factory or imaplib.IMAP4_SSL

    def _validate_config(self) -> Optional[str]:
        if not self.imap_host:
            return "IMAP_HOST is not configured."
        if not self.imap_user or self.imap_user == "your_email@gmail.com":
            return "IMAP_USER is not configured."
        if not self.imap_password or self.imap_password in {"your_app_password", "your_gmail_app_password"}:
            return "IMAP_PASSWORD is not configured."
        return None

    def _search_once(self, run_id: str, max_scan: int = 25) -> Optional[dict[str, str]]:
        client = self._imap_factory(self.imap_host, self.imap_port)
        try:
            client.login(self.imap_user, self.imap_password)
            status, _ = client.select(self.folder, readonly=True)
            if status != "OK":
                raise RuntimeError(f"Failed to select IMAP folder '{self.folder}': {status}")

            # Try targeted Subject search first, then scan recent messages as fallback.
            candidate_ids: list[bytes] = []
            typ, data = client.search(None, "HEADER", "Subject", run_id)
            if typ == "OK" and data and data[0]:
                candidate_ids = data[0].split()

            if not candidate_ids:
                typ_all, data_all = client.search(None, "ALL")
                if typ_all == "OK" and data_all and data_all[0]:
                    candidate_ids = data_all[0].split()[-max_scan:]

            for msg_num in reversed(candidate_ids):
                fetch_status, msg_data = client.fetch(msg_num, "(RFC822)")
                if fetch_status != "OK" or not msg_data:
                    continue

                raw_bytes: Optional[bytes] = None
                for part in msg_data:
                    if isinstance(part, tuple) and len(part) >= 2 and isinstance(part[1], (bytes, bytearray)):
                        raw_bytes = bytes(part[1])
                        break
                if raw_bytes is None:
                    continue

                parsed = email.message_from_bytes(raw_bytes)
                subject = _decode_mime_header(parsed.get("Subject"))
                body = _extract_email_text(parsed)
                msg_date = _decode_mime_header(parsed.get("Date"))

                if run_id in subject and run_id in body:
                    return {
                        "uid": msg_num.decode("utf-8", errors="replace"),
                        "subject": subject,
                        "date": msg_date,
                        "to": _decode_mime_header(parsed.get("To")),
                    }
            return None
        finally:
            try:
                client.logout()
            except Exception:
                pass

    def verify_receipt(
        self,
        run_id: str,
        recipient: str = "",
        timeout_seconds: float = 30.0,
        poll_interval_seconds: float = 3.0,
    ) -> EmailVerificationResult:
        """Poll IMAP inbox until an email containing run_id in subject and body arrives."""
        clean_run_id = run_id.strip()
        if not clean_run_id:
            return EmailVerificationResult(
                status="EMAIL_VERIFICATION_FAILED",
                run_id="",
                recipient=recipient,
                attempts=0,
                details="Cannot verify email receipt without a non-empty run_id.",
            )

        cfg_err = self._validate_config()
        if cfg_err:
            return EmailVerificationResult(
                status="EMAIL_VERIFICATION_FAILED",
                run_id=clean_run_id,
                recipient=recipient,
                attempts=0,
                details=cfg_err,
            )

        deadline = time.monotonic() + max(timeout_seconds, 0.0)
        attempts = 0
        last_error = ""

        while True:
            attempts += 1
            try:
                match = self._search_once(clean_run_id)
                if match is not None:
                    return EmailVerificationResult(
                        status="EMAIL_RECEIVED",
                        run_id=clean_run_id,
                        recipient=recipient or match.get("to", ""),
                        matched_uid=match.get("uid", ""),
                        matched_subject=match.get("subject", ""),
                        matched_date=match.get("date", ""),
                        attempts=attempts,
                        details=f"Confirmed email in IMAP folder '{self.folder}' matching run_id '{clean_run_id}'.",
                    )
            except Exception as exc:
                last_error = str(exc)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(poll_interval_seconds, remaining))

        reason = (
            f"IMAP error: {last_error}"
            if last_error
            else f"No email matching run_id '{clean_run_id}' arrived in '{self.folder}' within {timeout_seconds:.1f}s."
        )
        return EmailVerificationResult(
            status="EMAIL_VERIFICATION_FAILED",
            run_id=clean_run_id,
            recipient=recipient,
            attempts=attempts,
            details=reason,
        )
