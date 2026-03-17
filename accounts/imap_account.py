from __future__ import annotations

import imaplib
import re
import time
from datetime import datetime, timedelta, timezone
from email import message_from_bytes, policy
from email.mime.text import MIMEText
from email.utils import formatdate, getaddresses, parseaddr, parsedate_to_datetime
from typing import Any

from accounts.base import EmailAccount
from models import EmailMessage, IMAPAccountConfig
from utils import (
    build_quoted_original,
    build_reply_subject,
    combine_references,
    decode_mime_header,
    extract_text_body,
)


class IMAPAccount(EmailAccount):
    def __init__(self, config: IMAPAccountConfig, logger: Any) -> None:
        super().__init__(config, logger)
        self.config: IMAPAccountConfig = config
        self._imap: imaplib.IMAP4_SSL | None = None
        self._drafts_folder = "[Gmail]/Drafts"

    def connect(self) -> None:
        self._imap = imaplib.IMAP4_SSL(self.config.imap_server, self.config.imap_port)
        self._imap.login(self.config.email, self.config.password)
        self._drafts_folder = self._detect_drafts_folder()
        self.logger.info("[%s] Connected to IMAP", self.config.name)

    def fetch_unread_emails(self, lookback_hours: int) -> list[EmailMessage]:
        if self._imap is None:
            raise RuntimeError("IMAP account not connected")

        status, _ = self._imap.select("INBOX", readonly=True)
        if status != "OK":
            raise RuntimeError(f"[{self.config.name}] Could not select INBOX")

        status, data = self._imap.uid("search", None, "UNSEEN")
        if status != "OK":
            raise RuntimeError(f"[{self.config.name}] Could not search unread emails")

        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
        emails: list[EmailMessage] = []

        for uid in data[0].split():
            status, msg_parts = self._imap.uid("fetch", uid, "(RFC822)")
            if status != "OK" or not msg_parts:
                continue

            raw_bytes = b""
            for part in msg_parts:
                if isinstance(part, tuple) and len(part) == 2:
                    raw_bytes = part[1]
                    break
            if not raw_bytes:
                continue

            parsed = message_from_bytes(raw_bytes, policy=policy.default)

            received_at = self._parse_received_at(parsed)
            if received_at < cutoff:
                continue

            from_name, from_email = parseaddr(parsed.get("From", ""))
            subject = decode_mime_header(parsed.get("Subject", ""))
            body_text = extract_text_body(parsed).strip()
            if not body_text:
                continue

            to_emails = [addr for _, addr in getaddresses(parsed.get_all("To", [])) if addr]
            cc_emails = [addr for _, addr in getaddresses(parsed.get_all("Cc", [])) if addr]

            headers = {
                key: str(value)
                for key, value in parsed.items()
                if key
                in {
                    "List-Unsubscribe",
                    "Precedence",
                    "Auto-Submitted",
                    "X-Auto-Response-Suppress",
                    "In-Reply-To",
                    "References",
                    "Message-ID",
                }
            }

            is_calendar_invite = self._is_calendar_invite(parsed)
            if is_calendar_invite:
                continue

            message_id = (parsed.get("Message-ID") or "").strip()
            if not message_id:
                message_id = f"<imap-{uid.decode()}@{self.config.email}>"

            email_message = EmailMessage(
                account_name=self.config.name,
                account_email=self.config.email,
                account_protocol="imap",
                provider_message_id=uid.decode(),
                message_id=message_id,
                subject=subject,
                from_email=from_email,
                from_name=decode_mime_header(from_name),
                to_emails=to_emails,
                cc_emails=cc_emails,
                received_at=received_at,
                body_text=body_text,
                headers=headers,
                references=(parsed.get("References") or "").strip(),
                in_reply_to=(parsed.get("In-Reply-To") or "").strip(),
                is_calendar_invite=is_calendar_invite,
            )
            emails.append(email_message)

        return emails

    def draft_exists(self, original_email: EmailMessage) -> bool:
        if self._imap is None:
            raise RuntimeError("IMAP account not connected")

        status, _ = self._imap.select(self._quote_folder(self._drafts_folder), readonly=True)
        if status != "OK":
            self.logger.warning(
                "[%s] Could not select drafts folder '%s'",
                self.config.name,
                self._drafts_folder,
            )
            return False

        if original_email.message_id:
            msg_id = self._sanitize_search_term(original_email.message_id)
            criteria = f'(HEADER In-Reply-To "{msg_id}")'
            status, data = self._imap.uid("search", None, criteria)
            if status == "OK" and data and data[0].strip():
                return True

        subject = self._sanitize_search_term(build_reply_subject(original_email.subject))
        sender = self._sanitize_search_term(original_email.from_email)
        criteria = f'(HEADER Subject "{subject}" HEADER To "{sender}")'
        status, data = self._imap.uid("search", None, criteria)
        return status == "OK" and bool(data and data[0].strip())

    def create_draft(self, original_email: EmailMessage, draft_body: str) -> None:
        if self._imap is None:
            raise RuntimeError("IMAP account not connected")

        full_body = f"{draft_body.strip()}\n\n{build_quoted_original(original_email)}".strip()

        draft = MIMEText(full_body, _subtype="plain", _charset="utf-8")
        draft["From"] = self.config.email
        draft["To"] = original_email.from_email
        if original_email.cc_emails:
            draft["Cc"] = ", ".join(original_email.cc_emails)
        draft["Subject"] = build_reply_subject(original_email.subject)
        if original_email.message_id:
            draft["In-Reply-To"] = original_email.message_id

        refs = combine_references(original_email.references, original_email.message_id)
        if refs:
            draft["References"] = refs
        draft["Date"] = formatdate(localtime=True)

        status, _ = self._imap.append(
            self._quote_folder(self._drafts_folder),
            "\\Draft",
            imaplib.Time2Internaldate(time.time()),
            draft.as_bytes(),
        )
        if status != "OK":
            raise RuntimeError(f"[{self.config.name}] Failed to append draft")

    def disconnect(self) -> None:
        if self._imap is None:
            return

        try:
            self._imap.close()
        except Exception:
            pass

        try:
            self._imap.logout()
        except Exception:
            pass

        self._imap = None

    def _detect_drafts_folder(self) -> str:
        if self._imap is None:
            return "[Gmail]/Drafts"

        status, data = self._imap.list()
        if status != "OK" or not data:
            return "[Gmail]/Drafts"

        for entry in data:
            line = entry.decode(errors="replace")
            if "\\Drafts" not in line and "Drafts" not in line:
                continue

            match = re.search(r'"([^"]+)"\s*$', line)
            if match:
                return match.group(1)

            parts = line.split(" ")
            if parts:
                return parts[-1].strip('"')

        return "[Gmail]/Drafts"

    @staticmethod
    def _parse_received_at(parsed_message: Any) -> datetime:
        raw_date = parsed_message.get("Date", "")
        try:
            received_at = parsedate_to_datetime(raw_date)
        except Exception:
            received_at = datetime.now(timezone.utc)

        if received_at.tzinfo is None:
            received_at = received_at.replace(tzinfo=timezone.utc)

        return received_at.astimezone(timezone.utc)

    @staticmethod
    def _is_calendar_invite(parsed_message: Any) -> bool:
        content_type = (parsed_message.get_content_type() or "").lower()
        if content_type == "text/calendar":
            return True

        for part in parsed_message.walk() if parsed_message.is_multipart() else [parsed_message]:
            if (part.get_content_type() or "").lower() == "text/calendar":
                return True

        return False

    @staticmethod
    def _quote_folder(folder: str) -> str:
        return folder if folder.startswith('"') and folder.endswith('"') else f'"{folder}"'

    @staticmethod
    def _sanitize_search_term(value: str) -> str:
        return value.replace('"', "").replace("\\", "")
