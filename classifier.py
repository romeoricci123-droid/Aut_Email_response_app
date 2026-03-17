from __future__ import annotations

import logging
import re
from enum import Enum

from models import EmailMessage, GeminiConfig
from utils import GeminiTextGenerator, is_bulk_or_automated


class ClassificationLabel(str, Enum):
    NEEDS_REPLY = "NEEDS_REPLY"
    FYI_ONLY = "FYI_ONLY"
    SKIP = "SKIP"


CLASSIFICATION_PROMPT_TEMPLATE = """Classify this email into one of: NEEDS_REPLY, FYI_ONLY, SKIP

NEEDS_REPLY: The sender expects a response from the recipient (a question, request, invitation requiring confirmation, action item).
FYI_ONLY: Informational only, no response expected (announcements, meeting notes, shared documents).
SKIP: Automated/bulk email (newsletter, notification, system alert, marketing).

Respond with ONLY the classification label, nothing else.

Email:
From: {sender}
Subject: {subject}
Body: {body_preview}
"""


class EmailClassifier:
    def __init__(self, gemini_config: GeminiConfig, logger: logging.Logger) -> None:
        self.logger = logger
        self.generator = GeminiTextGenerator(gemini_config, logger)

    @property
    def prompt_tokens(self) -> int:
        return self.generator.total_prompt_tokens

    @property
    def output_tokens(self) -> int:
        return self.generator.total_output_tokens

    def classify(self, email_message: EmailMessage) -> ClassificationLabel:
        prompt = CLASSIFICATION_PROMPT_TEMPLATE.format(
            sender=email_message.from_email,
            subject=email_message.subject,
            body_preview=email_message.preview(500),
        )

        try:
            result = self.generator.generate(
                prompt,
                temperature=0.0,
                max_tokens=16,
            )
            parsed = self._parse_label(result.text)
            if parsed is not None:
                return parsed

            self.logger.warning(
                "[%s] Unexpected classification output '%s'; using heuristic",
                email_message.account_name,
                result.text,
            )
        except Exception as exc:
            self.logger.warning(
                "[%s] Classification failed; using heuristic. Error: %s",
                email_message.account_name,
                exc,
            )

        return self._heuristic_classification(email_message)

    @staticmethod
    def _parse_label(raw_text: str) -> ClassificationLabel | None:
        normalized = raw_text.upper().strip()
        match = re.search(r"\b(NEEDS_REPLY|FYI_ONLY|SKIP)\b", normalized)
        if not match:
            return None
        return ClassificationLabel(match.group(1))

    @staticmethod
    def _heuristic_classification(email_message: EmailMessage) -> ClassificationLabel:
        if is_bulk_or_automated(email_message.headers):
            return ClassificationLabel.SKIP

        combined = f"{email_message.subject} {email_message.body_text}".lower()
        if "?" in combined:
            return ClassificationLabel.NEEDS_REPLY
        if any(token in combined for token in ("please", "could you", "can you", "merci de", "svp")):
            return ClassificationLabel.NEEDS_REPLY
        return ClassificationLabel.FYI_ONLY
