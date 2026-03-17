from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from accounts.base import EmailAccount
from models import EWSAccountConfig, EmailMessage
from utils import build_quoted_original, build_reply_subject, combine_references, html_to_text


class EWSAccount(EmailAccount):
    def __init__(self, config: EWSAccountConfig, logger: Any) -> None:
        super().__init__(config, logger)
        self.config: EWSAccountConfig = config
        self._account: Any = None
        self._message_cls: Any = None
        self._mailbox_cls: Any = None

    def connect(self) -> None:
        from exchangelib import Account, Configuration, Credentials, DELEGATE, Mailbox, Message

        username = self.config.username
        if self.config.domain and "\\" not in username and "@" not in username:
            username = f"{self.config.domain}\\{username}"

        credentials = Credentials(username=username, password=self.config.password)
        configuration = Configuration(
            service_endpoint=self.config.server,
            credentials=credentials,
        )
        self._account = Account(
            primary_smtp_address=self.config.email,
            config=configuration,
            autodiscover=False,
            access_type=DELEGATE,
        )
        self._message_cls = Message
        self._mailbox_cls = Mailbox
        self.logger.info("[%s] Connected to EWS", self.config.name)

    def fetch_unread_emails(self, lookback_hours: int) -> list[EmailMessage]:
        if self._account is None:
            raise RuntimeError("EWS account not connected")

        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
        items = self._account.inbox.filter(
            is_read=False,
            datetime_received__gte=cutoff,
        ).order_by("-datetime_received")[:200]

        emails: list[EmailMessage] = []
        for item in items:
            message_class = (getattr(item, "message_class", "") or "").lower()
            is_calendar_invite = message_class.startswith("ipm.schedule")
            if is_calendar_invite:
                continue

            body_text = (getattr(item, "text_body", "") or "").strip()
            if not body_text:
                body_text = html_to_text(str(getattr(item, "body", "") or "")).strip()
            if not body_text:
                continue

            sender_obj = getattr(item, "sender", None) or getattr(item, "author", None)
            from_email = (getattr(sender_obj, "email_address", "") or "").strip()
            from_name = (getattr(sender_obj, "name", "") or "").strip()

            to_emails = [
                recipient.email_address
                for recipient in (getattr(item, "to_recipients", None) or [])
                if getattr(recipient, "email_address", None)
            ]
            cc_emails = [
                recipient.email_address
                for recipient in (getattr(item, "cc_recipients", None) or [])
                if getattr(recipient, "email_address", None)
            ]

            headers = self._extract_headers(item)
            message_id = (
                (getattr(item, "message_id", None) or "").strip()
                or (getattr(item, "internet_message_id", None) or "").strip()
                or headers.get("Message-ID", "").strip()
            )
            if not message_id:
                message_id = f"<ews-{item.id}@{self.config.email}>"

            received_at = getattr(item, "datetime_received", datetime.now(timezone.utc))
            if received_at.tzinfo is None:
                received_at = received_at.replace(tzinfo=timezone.utc)

            email_message = EmailMessage(
                account_name=self.config.name,
                account_email=self.config.email,
                account_protocol="ews",
                provider_message_id=str(getattr(item, "id", message_id)),
                message_id=message_id,
                subject=(getattr(item, "subject", "") or "").strip(),
                from_email=from_email,
                from_name=from_name,
                to_emails=to_emails,
                cc_emails=cc_emails,
                received_at=received_at,
                body_text=body_text,
                headers=headers,
                references=headers.get("References", ""),
                in_reply_to=headers.get("In-Reply-To", ""),
                is_calendar_invite=is_calendar_invite,
            )
            emails.append(email_message)

        return emails

    def draft_exists(self, original_email: EmailMessage) -> bool:
        if self._account is None:
            raise RuntimeError("EWS account not connected")

        if not original_email.message_id:
            return False

        try:
            if self._account.drafts.filter(in_reply_to=original_email.message_id).exists():
                return True
        except Exception:
            pass

        reply_subject = build_reply_subject(original_email.subject).lower()
        sender = original_email.from_email.lower()

        try:
            for draft in self._account.drafts.order_by("-datetime_created")[:100]:
                draft_in_reply_to = (getattr(draft, "in_reply_to", "") or "").strip()
                draft_references = (getattr(draft, "references", "") or "").strip()
                draft_subject = (getattr(draft, "subject", "") or "").strip().lower()

                draft_to = ",".join(
                    recipient.email_address
                    for recipient in (getattr(draft, "to_recipients", None) or [])
                    if getattr(recipient, "email_address", None)
                ).lower()

                if draft_in_reply_to == original_email.message_id:
                    return True
                if original_email.message_id and original_email.message_id in draft_references:
                    return True
                if draft_subject == reply_subject and sender and sender in draft_to:
                    return True
        except Exception as exc:
            self.logger.warning(
                "[%s] Failed while checking existing EWS drafts: %s",
                self.config.name,
                exc,
            )

        return False

    def create_draft(self, original_email: EmailMessage, draft_body: str) -> None:
        if self._account is None or self._message_cls is None or self._mailbox_cls is None:
            raise RuntimeError("EWS account not connected")

        reply_subject = build_reply_subject(original_email.subject)
        combined_references = combine_references(
            original_email.references,
            original_email.message_id,
        )
        full_body = f"{draft_body.strip()}\n\n{build_quoted_original(original_email)}".strip()

        to_recipients = []
        if original_email.from_email:
            to_recipients.append(self._mailbox_cls(email_address=original_email.from_email))

        cc_recipients = [
            self._mailbox_cls(email_address=email)
            for email in original_email.cc_emails
            if email
        ]

        draft = self._message_cls(
            account=self._account,
            folder=self._account.drafts,
            subject=reply_subject,
            body=full_body,
            to_recipients=to_recipients,
            cc_recipients=cc_recipients,
            in_reply_to=original_email.message_id or None,
            references=combined_references or None,
        )
        draft.save()

    def disconnect(self) -> None:
        self._account = None

    @staticmethod
    def _extract_headers(item: Any) -> dict[str, str]:
        headers: dict[str, str] = {}

        for attr in ("headers", "internet_message_headers"):
            raw_headers = getattr(item, attr, None)
            if not raw_headers:
                continue

            for header in raw_headers:
                name = getattr(header, "name", "")
                value = getattr(header, "value", "")
                if name:
                    headers[name] = str(value)

        return headers
